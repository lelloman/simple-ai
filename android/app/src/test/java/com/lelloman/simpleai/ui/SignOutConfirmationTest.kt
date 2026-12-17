package com.lelloman.simpleai.ui

import androidx.activity.ComponentActivity
import androidx.activity.ComponentDialog
import androidx.annotation.StringRes
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasAnyAncestor
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isDialog
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import com.lelloman.lellodesign.LelloAppearance
import com.lelloman.simpleai.R
import com.lelloman.simpleai.cloud.GatewayAccount
import com.lelloman.simpleai.ui.theme.SimpleAITheme
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import kotlinx.coroutines.flow.MutableStateFlow
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowDialog

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w411dp-h891dp-xxhdpi")
class SignOutConfirmationTest {
    @get:Rule val compose = createAndroidComposeRule<ComponentActivity>()

    private val signedIn = MutableStateFlow(true)
    private val viewModel = mockk<CapabilitiesViewModel>(relaxed = true) {
        every { state } returns MutableStateFlow(CapabilitiesState())
        every { gatewaySignedIn } returns signedIn
        every { gatewaySigningIn } returns MutableStateFlow(false)
        every { gatewayAccount } returns MutableStateFlow(GatewayAccount("https://ai.example.com", "Ada Example"))
        every { gatewayAuthError } returns MutableStateFlow(null)
        every { cloudEndpoint } returns MutableStateFlow("https://ai.example.com")
        every { signOutGateway() } answers { signedIn.value = false }
    }

    private fun text(@StringRes id: Int) = compose.activity.getString(id)
    private fun assertNotAsking() = compose.onNodeWithText(text(R.string.gateway_sign_out_title)).assertDoesNotExist()

    @Before fun askToSignOut() {
        compose.setContent { SimpleAITheme(darkTheme = false) { SettingsScreen(viewModel, LelloAppearance.System, {}, {}) } }
        compose.onNodeWithText(text(R.string.gateway_sign_out)).performClick()
        compose.onNodeWithText(text(R.string.gateway_sign_out_title)).assertIsDisplayed()
        verify(exactly = 0) { viewModel.signOutGateway() }
    }

    @Test fun cancelKeepsTheAccountSignedIn() {
        compose.onNodeWithText(text(R.string.ui_cancel)).performClick()
        assertNotAsking()
        verify(exactly = 0) { viewModel.signOutGateway() }
        compose.onNodeWithText("Ada Example").assertIsDisplayed()
    }

    @Test fun backKeepsTheAccountSignedIn() {
        compose.runOnUiThread { (ShadowDialog.getLatestDialog() as ComponentDialog).onBackPressedDispatcher.onBackPressed() }
        assertNotAsking()
        verify(exactly = 0) { viewModel.signOutGateway() }
    }

    @Test fun confirmSignsOutOnce() {
        compose.onNode(hasText(text(R.string.gateway_sign_out)) and hasAnyAncestor(isDialog())).performClick()
        verify(exactly = 1) { viewModel.signOutGateway() }
        assertNotAsking()
        compose.onNodeWithText(text(R.string.gateway_status_signed_out)).assertIsDisplayed()
    }

    @Test fun questionClosesWhenTheAccountIsGone() {
        signedIn.value = false
        assertNotAsking()
        signedIn.value = true
        assertNotAsking()
    }
}
