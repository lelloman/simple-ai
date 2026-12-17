package com.lelloman.simpleai.ui

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.view.Gravity
import android.view.WindowManager
import android.view.inspector.WindowInspector
import androidx.activity.ComponentActivity
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.AndroidComposeTestRule
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
import androidx.test.ext.junit.rules.ActivityScenarioRule
import com.lelloman.lellodesign.LelloAppearance
import com.lelloman.simpleai.access.ClientAccess
import com.lelloman.simpleai.capability.CapabilityStatus
import com.lelloman.simpleai.cloud.GatewayAccount
import com.lelloman.simpleai.download.StorageInfo
import com.lelloman.simpleai.model.LocalAIModel
import com.lelloman.simpleai.ui.theme.SimpleAITheme
import io.mockk.every
import io.mockk.mockk
import java.io.File
import kotlinx.coroutines.flow.MutableStateFlow
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/**
 * Renders every screen inside the app shell with made-up data, light and dark, on a phone and a wide
 * window, into `build/screenshots/design/`. Shadows are not drawn. It asserts only that each state renders.
 */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class DesignScreenshotTest {
    @get:Rule val compose = createAndroidComposeRule<ComponentActivity>()

    private val scene = mutableStateOf<Scene?>(null)
    private val dark = mutableStateOf(false)

    @Test @Config(sdk = [35], qualifiers = "w411dp-h891dp-xhdpi")
    fun phone() = capture("phone")

    @Test @Config(sdk = [35], qualifiers = "w1280dp-h800dp-hdpi")
    fun wide() = capture("wide")

    private class Scene(
        val name: String,
        val tab: String,
        val title: String? = null,
        val account: String? = null,
        val prepare: AndroidComposeTestRule<ActivityScenarioRule<ComponentActivity>, ComponentActivity>.() -> Unit = {},
        val content: @Composable () -> Unit,
    )

    private fun capture(size: String) {
        compose.setContent {
            val current = scene.value
            if (current != null) key(current, dark.value) {
                SimpleAITheme(darkTheme = dark.value) {
                    AppShell(
                        title = current.title, selectedId = current.tab, signedIn = current.account != null, username = current.account,
                        onBack = if (current.title == null) null else ({}), onAccount = {}, onNavigate = {},
                    ) { padding -> Box(Modifier.padding(padding).consumeWindowInsets(padding)) { current.content() } }
                }
            }
        }
        // Under Robolectric a text field in a dialog on a phone never settles; phones have no sidebar either.
        val shown = scenes().filter { size == "wide" || !it.name.startsWith("settings-server") && it.name != "rail" }
        for (value in shown) for (isDark in listOf(false, true)) {
            scene.value = value
            dark.value = isDark
            settle()
            value.prepare(compose)
            settle()
            save("${value.name}-$size-${if (isDark) "dark" else "light"}")
            scene.value = null
            settle()
        }
    }

    private fun settle() = compose.waitForIdle()

    /** Draws the activity and any dialog or menu window above it into one image. */
    private fun save(name: String) = compose.runOnUiThread {
        val activity = compose.activity.window.decorView
        val bitmap = Bitmap.createBitmap(activity.width, activity.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        activity.draw(canvas)
        WindowInspector.getGlobalWindowViews().filter { it !== activity && it.width > 0 && it.isShown }.forEach { view ->
            val params = view.layoutParams as WindowManager.LayoutParams
            if (params.flags and WindowManager.LayoutParams.FLAG_DIM_BEHIND != 0) canvas.drawColor(Color.argb((params.dimAmount * 255).toInt(), 0, 0, 0))
            val popup = params.gravity and Gravity.TOP == Gravity.TOP && params.gravity != Gravity.NO_GRAVITY
            canvas.save()
            canvas.translate(
                if (popup) params.x.toFloat() else (activity.width - view.width) / 2f,
                if (popup) params.y.toFloat() else (activity.height - view.height) / 2f,
            )
            view.draw(canvas)
            canvas.restore()
        }
        val out = File("build/screenshots/design/$name.png")
        out.parentFile?.mkdirs()
        out.outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    }

    private fun scenes(): List<Scene> {
        val size = LocalAIModel.SIZE_BYTES
        val downloading = CapabilityStatus.Downloading((size * 0.42).toLong(), size)
        val failed = CapabilityStatus.Error("The download stopped because there is no internet connection.", canRetry = true)
        val languages = setOf("en", "it", "fr", "es")
        val ready = CapabilitiesState(
            voiceCommandsStatus = CapabilityStatus.Ready, localAiStatus = downloading, translationStatus = CapabilityStatus.Ready,
            downloadedLanguages = languages, downloadJobs = mapOf("local" to "RUNNING"),
            storage = StorageInfo(totalBytes = 128_000_000_000, availableBytes = 41_300_000_000, usedBytes = 1_160_000_000),
        )
        val fresh = CapabilitiesState(
            voiceCommandsStatus = CapabilityStatus.NotDownloaded(1), localAiStatus = CapabilityStatus.NotDownloaded(1),
            translationStatus = CapabilityStatus.NotDownloaded(1), storage = ready.storage,
        )
        val text = "The meeting is tomorrow at nine. Please bring the signed documents."
        val translated = TranslationState(
            draft = TranslationDraft(text = text, source = "auto", target = "it"),
            translatedText = "La riunione è domani alle nove. Per favore, porta i documenti firmati.", detectedLanguage = "en",
        )
        val server = "https://ai.example.com"

        @Composable fun detail(voice: Boolean, status: CapabilityStatus, job: String? = null) = ModelDetailContent(voice, status, job, {}, {}, {})
        @Composable fun translate(state: TranslationState, downloaded: Set<String> = languages, checking: Boolean = false) =
            TranslationContent(downloaded, checking, state, {}, {}, {})
        fun settings(
            name: String, state: CapabilitiesState = ready, signedIn: Boolean = false, signingIn: Boolean = false, username: String? = null,
            endpoint: String = server, error: String? = null,
            prepare: AndroidComposeTestRule<ActivityScenarioRule<ComponentActivity>, ComponentActivity>.() -> Unit = {},
        ): Scene {
            val viewModel = viewModel(state, signedIn, signingIn, username, endpoint, error)
            return Scene(name, "settings", account = username, prepare = prepare) {
                SettingsScreen(viewModel, LelloAppearance.System, {}, {})
            }
        }
        val languagesModel = viewModel(ready.copy(downloadingLanguages = setOf("de")))

        return listOf(
            Scene("models", "models", account = "Ada Example") { ModelsContent(ready, {}, {}) },
            Scene("rail", "models", account = "Ada Example", prepare = { onNodeWithContentDescription("Collapse sidebar").performClick() }) { ModelsContent(ready, {}, {}) },
            Scene("models-fresh", "models") { ModelsContent(fresh, {}, {}) },
            Scene("models-problem", "models") {
                ModelsContent(fresh.copy(voiceCommandsStatus = failed, localAiStatus = failed, downloadJobs = mapOf("voice" to "FAILED", "local" to "CANCELLED")), {}, {})
            },
            Scene("model-download", "models", "Voice Commands") { detail(true, fresh.voiceCommandsStatus) },
            Scene("model-downloading", "models", "Local AI") { detail(false, downloading, "RUNNING") },
            Scene("model-paused", "models", "Local AI") { detail(false, failed, "CANCELLED") },
            Scene("model-failed", "models", "Local AI") { detail(false, failed, "FAILED") },
            Scene("model-ready", "models", "Local AI") { detail(false, CapabilityStatus.Ready) },
            Scene("model-delete", "models", "Local AI", prepare = { onNodeWithText("Remove model").performClick() }) { detail(false, CapabilityStatus.Ready) },
            Scene("languages", "models", "Manage languages") { TranslationLanguagesScreen(languagesModel) {} },
            Scene("languages-no-match", "models", "Manage languages", prepare = { onNode(hasSetTextAction()).performTextReplacement("Klingon") }) {
                TranslationLanguagesScreen(languagesModel) {}
            },
            Scene("language-delete", "models", "Manage languages", prepare = { onNodeWithContentDescription("Delete Italian language pack").performClick() }) {
                TranslationLanguagesScreen(languagesModel) {}
            },
            Scene("translate", "translate") { translate(translated) },
            Scene("translate-menu", "translate", prepare = { onNode(hasText("Italian") and hasText("To")).performClick() }) { translate(TranslationState(TranslationDraft(text, "en", "it"))) },
            Scene("translate-busy", "translate") { translate(TranslationState(TranslationDraft(text, "en", "it"), isTranslating = true)) },
            Scene("translate-failed", "translate") { translate(TranslationState(TranslationDraft(text, "en", "it"), error = "The Italian language pack is damaged. Download it again.")) },
            Scene("translate-empty", "translate") { translate(TranslationState(), emptySet()) },
            Scene("translate-checking", "translate") { translate(TranslationState(), emptySet(), checking = true) },
            Scene("apps", "apps") { ConnectedAppsContent(apps, { _, _ -> }, ::metadata) },
            Scene("apps-empty", "apps") { ConnectedAppsContent(emptyList(), { _, _ -> }, ::metadata) },
            settings("settings", signedIn = true, username = "Ada Example"),
            settings("settings-sign-out", signedIn = true, username = "Ada Example", prepare = { onNodeWithText("Sign out").performClick() }),
            settings("settings-signed-out"),
            settings("settings-no-server", endpoint = ""),
            settings("settings-signing-in", signingIn = true),
            settings("settings-problem", ready.copy(serviceError = "SimpleAI disconnected. Waiting for reconnection; you can also retry."),
                error = "Sign-in failed or was cancelled. Try again."),
            settings("settings-server", prepare = { onNodeWithText("Cloud AI server").performClick() }),
            settings("settings-server-invalid", prepare = {
                onNodeWithText("Cloud AI server").performClick(); settle()
                onNode(hasSetTextAction()).performTextReplacement("http://ai")
            }),
            Scene("about", "settings", "About") { AboutScreen {} },
            Scene("about-help", "settings", "About", prepare = { onNodeWithText("How to connect an app").performClick() }) { AboutScreen {} },
        )
    }

    private fun viewModel(
        state: CapabilitiesState, signedIn: Boolean = false, signingIn: Boolean = false, username: String? = null, endpoint: String = "", error: String? = null,
    ) = mockk<CapabilitiesViewModel>(relaxed = true) {
        every { this@mockk.state } returns MutableStateFlow(state)
        every { gatewaySignedIn } returns MutableStateFlow(signedIn)
        every { gatewaySigningIn } returns MutableStateFlow(signingIn)
        every { gatewayAccount } returns MutableStateFlow(username?.let { GatewayAccount(endpoint, it) })
        every { gatewayAuthError } returns MutableStateFlow(error)
        every { cloudEndpoint } returns MutableStateFlow(endpoint)
    }

    private val apps = listOf(
        ClientAccess.Client("maps", "com.example.maps", false),
        ClientAccess.Client("budget", "com.example.familybudgetplanner.expensetracker, com.example.familybudgetplanner.widget", false),
        ClientAccess.Client("chat", "com.example.chat", true),
        ClientAccess.Client("calendar", "com.example.calendar", true),
        ClientAccess.Client("gone", "org.example.uninstalled", true),
    )

    @Composable
    private fun metadata(packages: List<String>): AppMetadata = when (packages.first()) {
        "com.example.maps" -> AppMetadata("Maps", icon("M", 0xFF4285F4.toInt()))
        "com.example.familybudgetplanner.expensetracker" -> AppMetadata("Family Budget Planner & Expense Tracker", icon("F", 0xFF8E24AA.toInt()))
        "com.example.chat" -> AppMetadata("Chat", icon("C", 0xFF34A853.toInt()))
        "com.example.calendar" -> AppMetadata("Calendar", icon("31", 0xFFD98E04.toInt()))
        else -> AppMetadata(null, null)
    }

    private fun icon(letter: String, color: Int) = Bitmap.createBitmap(144, 144, Bitmap.Config.ARGB_8888).also { bitmap ->
        val canvas = Canvas(bitmap)
        canvas.drawColor(color)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        paint.color = Color.WHITE
        paint.textSize = if (letter.length == 1) 80f else 62f
        paint.typeface = Typeface.DEFAULT_BOLD
        paint.textAlign = Paint.Align.CENTER
        canvas.drawText(letter, 72f, 98f, paint)
    }.asImageBitmap()
}
