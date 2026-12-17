# Android LelloDesign adoption

SimpleAI uses the published `com.lelloman:lellodesign-compose:0.8.0` from
Fucina's Maven registry. The design rules are in the `lellodesign` repository:
`docs/design-language.md`, `docs/upgrades/` and the screen specifications. To
upgrade, change the version in `android/app/build.gradle.kts` and follow the
library's guide for that version.

Building needs Fucina access (LAN or household VPN, private DNS, a JVM that
trusts its CA) and a read token: `FUCINA_MAVEN_TOKEN`, or the workstation file
`~/.config/fucina/lellodesign-maven-consume.token` when the variable is unset.
The token is a build credential only; it never reaches the APK.

## How SimpleAI applies the language

- **Palette.** `green`, light and dark. Appearance is Light/Dark/System in
  **Settings → Appearance**, defaults to System and persists locally. Wallpaper
  dynamic colors do not override product identity.
- **Shell.** `ui/AppShell.kt` is the one `LelloScaffold`. Phones use four bottom
  destinations with Material Symbols Outlined glyphs; detail pages show Back and
  hide the bottom navigation. At 760 dp navigation becomes the collapsible
  sidebar, with the account at its foot. The menu is flat: nothing in the app
  needs a navigation tree. The account shows the name from the gateway sign-in,
  or "Not signed in" with a plain person icon; no name is invented.
- **Type.** The serif is only for the product name in the sidebar, page titles
  and dialog titles. Everything else is Inter: `titleLarge` for section titles,
  `bodyLarge` at weight 500 for row titles, `LelloTextStyles.caption` for the
  line below, `numeral` and `timestamp` for sizes. Nothing uses a `headline*`
  style by hand or a monospace font.
- **Panels.** Content sits on the tinted page in bordered 20 dp panels, under
  open section titles with no rules. Short groups are a `LelloList` of
  `PanelRow`, `NavigationRow` and `DetailRow`. Lazy lists (Apps, Manage
  languages) use `LazyPage` and `panelItems`, which draw the same panel slice by
  slice. These are in `ui/AppControls.kt`.
- **Widths.** Models and Apps fill the workspace. Settings, About, a model's page
  and Manage languages stop at 720 dp, Translate at 640 dp, gutters included.
- **Status.** `LelloStatus`, a dot and a word: downloaded or approved `success`,
  downloading `info`, paused or waiting for approval `warning`, needs attention
  `error`, everything else neutral (a null tone).
- **Actions.** Pills that size to their content. Download, Translate and Sign in
  stay beside what they act on, as in a utility screen, so the header holds no
  action. A step has one solid button; Approve is outlined because a list can
  hold many. Removing and revoking are quiet text buttons in the error color.
  Deleting asks first, and only that dialog has a solid red button. Signing out
  asks first too, with a plain primary button because nothing is lost.
- **Fields, menus, dialogs.** The library's `LelloTextField`, `LelloConfirmDialog`
  and `LelloDialog`. The language menu is Material's exposed menu with the
  library's fill, corners, edge and depth: it opens on the whole field and takes
  its width, which `LelloDropdownMenu` does not do.
- **States.** Empty pages use `LelloState` with the round empty icon, loading
  uses `LelloLoader`, failures use `LelloAlert`. Download progress keeps
  Material's bar because it shows a real amount.
- **Connection.** No connection dot is shown: configuration and sign-in do not
  establish an active server connection.

App routes, approvals, downloads, translations and authentication remain
app-owned.

## Screenshots

`DesignScreenshotTest` renders every screen in the shell with made-up data, on a
phone and a wide window, light and dark:

```bash
cd android
./gradlew :app:testDebugUnitTest --tests '*DesignScreenshotTest'
```

Images land in `android/app/build/screenshots/design/`. Robolectric draws no
shadows, makes phone dialogs as wide as the screen, and cannot render the Cloud
AI server dialog on a phone; check those on a device or emulator.

## Product mark

The product mark is **Spark**: one large four-pointed spark with two small
ones above it, three filled shapes on a `0 0 100 100` artboard. Canonical vector
artwork is `design/simpleai-spark.svg`. Its tones are the green palette's light
(`#b9ffd2`, top-right spark), medium (`#3ddc84`, top-left spark) and strong
(`#006c45`, the large spark and SimpleAI's primary). It replaced the earlier H02
two-hemisphere brain mark. The artwork colors remain fixed across appearance
modes.

Following the LelloDesign Crumbles pattern, the adaptive launcher foreground
(`ic_launcher_foreground`, 108 dp, viewport 100) draws the artwork unchanged in a
group scaled 0.62 about the centre (so the whole mark sits inside the 66 dp
safe circle), on a white background layer. Android themed
icons (`ic_launcher_monochrome`) use the same geometry in solid monochrome.
Legacy launchers (API 24-25) have density-specific lossless WebP exports: the
artwork at 0.8 scale on a white tile with 22% corner radius, and at 0.72 scale on
a white circle for the round icon. In the app, the scaffold shows the same
geometry as a single-colour symbol (`ic_brand_symbol`) inside
`LelloProductMark`, a rounded square in the primary color. A web favicon, when one is needed, is generated with
LelloDesign's `scripts/build-favicons.py design/simpleai-spark.svg --theme
green-light`.
