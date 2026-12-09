# Accounts database

SimpleAI keeps its state in two SQLite files:

| File | Config | Holds | Back up? |
| --- | --- | --- | --- |
| `accounts.db` | `[database] accounts_url` (`SIMPLEAI__DATABASE__ACCOUNTS_URL`); default `accounts.db` beside the audit database | `users`, `api_keys`, `runners`, `migrations` | **Yes, the whole file, every night** |
| `audit.db` | `[database] url` (`SIMPLEAI__DATABASE__URL`) | request/response logs and metrics: `requests`, `responses`, `response_inference_metrics`, `runner_metrics`, `model_context_metrics` | No; it is logs, pruned by [retention](audit-durability.md), and can be large |

The async job store (`[jobs] database_path`) is a third, transient file: queued
work and results that expire within hours. It is not backed up either.

## Why these tables

The accounts database holds what cannot be recreated from anything else:

- `users`: who exists, their e-mail, and whether an administrator disabled them.
  A disabled flag lost from a backup would silently re-enable the account.
- `api_keys`: key hashes (and, for retrievable keys, the plaintext), names,
  roles and revocation. Losing it breaks every API-key client; losing only the
  `revoked` flag would revive revoked keys.
- `runners`: name, MAC address, machine type, last known models, and the
  enabled/draining/disabled state an administrator chose. Wake-on-LAN of a
  sleeping runner needs the MAC before it has ever connected since a restart.
- `migrations`: which one-off data migrations ran (see below).

Everything else is logs or derived from logs: `runner_metrics` and
`model_context_metrics` are running averages of request latencies and speeds,
rebuilt by traffic. They stay in `audit.db`.

`last_seen_at` (users) and `last_used_at` (API keys) live in the accounts file
too; they change with traffic, so the file's modification time is not a sign of
configuration changes.

## Backing up

Copy the file with SQLite, not with `cp` alone, because it is in WAL mode:

```bash
sqlite3 /path/to/accounts.db ".backup /backup/accounts.db"
```

or copy `accounts.db`, `accounts.db-wal` and `accounts.db-shm` together while the
gateway is stopped. The file is small (kilobytes). It contains retrievable API
key secrets in plaintext and SHA-256 hashes of the others, so treat the backup
as a secret.

## Upgrade from a single audit.db

On start the gateway opens `audit.db`, attaches `accounts.db` (creating it if
needed) and creates the accounts tables. If the `migrations` table has no
`import-legacy-audit-tables` row, it copies every row of `users`, `api_keys`
and `runners` from `audit.db` into the accounts database and records that row,
all in one transaction:

- Fresh install: nothing to copy; the marker is recorded and `audit.db` gets no
  identity tables at all.
- Existing install: all rows are copied with their ids, hashes, plaintext
  secrets, roles, revocations and runner states. Columns an old `audit.db`
  lacks take their defaults.
- Rerun: with the marker present the copy is skipped, so later starts never
  copy again and never overwrite newer accounts data.
- Failure (a row that does not fit): the transaction rolls back, nothing is
  recorded, the gateway refuses to start with
  `importing <table> from audit.db into the accounts database: ...`, and the
  next start tries again.
- An accounts table that already has rows (put there by an operator) is not
  imported into.

The old tables in `audit.db` are left exactly as they were, neither altered nor
dropped, so the previous image still starts against the same `audit.db`. They
are no longer updated. A later release can drop them once rolling back past
this change is no longer wanted.

### Rolling back

The previous image reads `users`, `api_keys` and `runners` from `audit.db`,
which froze at the upgrade. Changes made after the upgrade (new users or keys,
revocations, runner state changes) are not visible to it, and changes it makes
are not carried forward when upgrading again, because the import runs once. To
re-import after such a round trip, stop the gateway, delete the
`import-legacy-audit-tables` row and empty the three accounts tables (or move
`accounts.db` aside), then start it. Re-revoke any key revoked while
rolled back.

## Queries across the two files

Every connection opens `audit.db` as `main` and attaches the accounts file as
`accounts`. Identity tables are always named `accounts.users`,
`accounts.api_keys` and `accounts.runners`; the log tables stay unqualified.
Joins (request history and activity summary with user e-mails, users with
request counts, API keys with owner e-mails) run as ordinary SQL joins across
the attached file.

SQLite foreign keys cannot cross files, so foreign-key enforcement is off on
these connections (`requests.user_id` still declares `REFERENCES users`, which
now lives in the other file). The gateway creates a user before it logs that
user's requests or creates keys for them, as it did before.

A write batch touching both files (for example a request row plus a key's
`last_used_at`) commits each file atomically, but not the two together; a
crash between them can at worst lose a `last_used_at`/`last_seen_at` update.

## API key storage

Each key is created either:

- `hashed_only` (default): only the hash is stored. The plaintext appears once,
  in the creation response, and cannot be shown again.
- `retrievable`: the SHA-256 hash and the plaintext are stored. An
  administrator can show the key again from the dashboard (or
  `GET /admin/api/keys/{id}/secret`). The plaintext is then also in every
  backup of `accounts.db`.

Choose it in the admin dashboard (API keys, **Storage**) or with
`"storage": "retrievable" | "hashed_only"` in `POST /admin/api/keys`. Leaving it
out creates a hashed-only key (before the accounts database, every new key was
retrievable). Keys created before retrievable
secrets existed already have no plaintext and stay that way; `secret_available`
in `GET /admin/api/keys` tells the two kinds apart.
