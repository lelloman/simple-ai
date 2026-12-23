# DeepSeek V4.1 Flash on halo1 + halo2

`code:smart` is DeepSeek V4.1 Flash (Unsloth `UD-Q2_K_XL`, 335 GB) split in
half across the two Strix Halos by [Gufo](https://github.com/gufo-org/gufo)
0.44.0, over two USB4 cables carrying RDMA. Each machine holds about 93 GiB of
weights and about 107 GiB of GPU memory in all.

| | halo2 (rank 0) | halo1 (rank 1) |
| --- | --- | --- |
| Unit | `simple-ai-deepseek@<folder>.service`, started by the runner | `simple-ai-deepseek-rank1.service`, enabled |
| Serves | HTTP on `127.0.0.1:8732` | nothing; waits for rank 0 |
| Pairing | listens on `192.168.1.103:29600-29602` | connects to it |
| USB4 address (`tbv0`) | `192.168.240.2` | `192.168.240.1` |

## How a request gets served

1. A `code:smart` request reaches halo2's runner, whose `halogen` engine runs
   in Gufo mode (`api = "gufo"`) and starts `simple-ai-deepseek@deepseek41-q2.service`.
2. `pair-reserve.sh acquire` wakes halo1 through idle-manager and reserves its
   GPU through halo1's runner (`PUT /resource-reservations/gpu:0`). halo1's
   runner finishes in-flight work, stops Qwen4/gemma and stops advertising
   them, so `class:fast` goes to the RTX meanwhile. The holder is
   `deepseek-pair:<folder>`.
3. `gufo-rank.sh 0 <folder>` starts rank 0. Rank 1, waiting on halo1, reads
   the folder from the reservation, starts, pairs over the cable and both
   load their halves: about 45 s from a warm page cache,
   3 minutes cold.
4. While they run, both sides renew the reservation every 10 s and keep halo1
   awake. When the runner stops DeepSeek (30 minutes without a request,
   `engine_idle_unload_secs`; another GPU engine on halo2; an admin unload), rank 1
   exits and restarts waiting, the reservation is released, and halo1 serves
   `class:fast` again. If halo2 disappears, the
   reservation expires after 3 minutes.

halo1's runner keeps reservations in memory: restarting it while the pair runs
drops the reservation until the next renewal, 10 s at most. Rank 1 tolerates
that for 30 s, but stops at once if the holder names another folder.

## The uncensored variant

`deepseek-v4.1-flash-uncensored-ud-q2-k-xl` is the same model with
dealignai's uncensoring edits patched in ([uncensored/](uncensored/README.md)),
in `~/gufo-models/deepseek41-q2-uncensored` on both machines. It is a variant
of the same engine (`[[engines.halogen.variants]]`), served by
`simple-ai-deepseek@deepseek41-q2-uncensored.service`.

- With nothing loaded, `code:smart` and `class:big` (and the regular ID)
  load the regular model.
- Only a request naming the uncensored ID loads it. From then on it also
  answers `code:smart`, `class:big` and the regular ID, and the runner reports
  both IDs as loaded.
- That lasts until something stops its unit: 30 minutes without a request,
  an admin unload, another engine taking halo2's GPU, halo2 powering off, or
  the unit crashing. Nothing restarts
  it for a regular request; the next one loads the regular model.

Each switch is a full reload, about 4.5 minutes cold. Its license forbids
serving it to anyone other than its licensee, so keep the gateway from
letting others name its ID.

## Measured (2026-12-21, no H2H, one cable at 20 Gb/s x2 and one at 10)

- RDMA link: 34.2 Gbit/s (`ib_write_bw`, 4 MiB writes).
- Decode with DSpark: 34-45 tokens/s for one user.
- Prefill: about 1,480 tokens/s at 8K tokens.
- Load: 187 s the first time, which includes hashing the files.

## Setting up a host

Once per machine, as described in each script's header:

1. `sudo ./setup-host.sh`, then reboot: Linux 7.3, the donnerkeule RDMA driver
   with `thunderbolt_net` blacklisted, the `tbv0` dummy device, memory limits,
   firewall ports, GTT size. halo2 needed Secure Boot turned off in the BIOS,
   because its MOK enrollment never showed.
2. The model in `~/gufo-models/deepseek41-q2` (`UD-Q2_K_XL/`, the DSpark
   drafter and `mmproj-BF16.gguf`), checked against Gufo's `models.lock.json`,
   and the patched copy in `~/gufo-models/deepseek41-q2-uncensored`.
   `--model` is given as a file path, because Gufo only resolves the
   `deepseek41-q2` ID for files installed with `gufo model install`.
3. `./build-usb4-provider.sh`: the image's rdma-core has no USB4 provider.
4. The same pairing secret in `~/gufo-usb4/tp.token` on both machines
   (`head -c 32 /dev/urandom`, mode 600).
5. The same reservation token in `~/.config/simple-ai/reservation.token` on
   both machines (mode 600), and as `[reservations] token` in halo1's runner
   config.

`scripts/deploy-fleet.sh` then installs the scripts and units with the runner.

## Checks

```sh
cat /sys/bus/thunderbolt/devices/*-2/rx_speed          # each cable's speed
ls /sys/class/infiniband                               # usb4_rdma0, 1, 5, 6
journalctl --user -u simple-ai-deepseek -f             # halo2
journalctl --user -u simple-ai-deepseek-rank1 -f       # halo1
```

`event=tp_paired ... transport=rdma` in either log means the pair is up.

## Rolling back to Flash-Next

In halo2's runner config, restore the commented Halogen block and point
`code:smart` at `qwen3.8-flash-next-uncensored-iq4xs`, then redeploy halo2.
Flash-Next's weights and `simple-ai-halogen.service` are still on halo2.
halo1's rank 1 can stay: it waits without using GPU memory.

## Revisit: batching on a newer Gufo

Gufo 0.44.0 never batches DeepSeek across the pair. Every request logs
`batch_width=1 plan=serial-fallback`, with 1, 2 or 4 sessions, speculative
decoding on or off, and 262k or 32k context (tested 2026-12-23). Parallel
requests only take turns, so `gufo-rank.sh` runs one session and queues them.

When a Gufo release mentions batched decode for DeepSeek V4.1 under tensor
parallelism, bump `GUFO_IMAGE` on both halos. Deploy only while neither rank
is running or loading. Then run 1, 2 and 4 parallel 512-token requests with
`--sessions 4`, with speculative on and off, and check `batch_width` in rank
0's log. Raise `SESSIONS` if the combined rate beats today's baseline:

| Parallel 512-token requests | 1 | 2 | 4 |
|---|---|---|---|
| Speculative (dspark), tok/s combined | 33.6 | 29.4 | 28.2 |
| Speculative off, tok/s combined | 26.0 | 25.9 | 26.1 |
