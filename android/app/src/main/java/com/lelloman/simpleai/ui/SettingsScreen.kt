package com.lelloman.simpleai.ui

import android.content.Intent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Person
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.lelloman.lellodesign.LelloAlert
import com.lelloman.lellodesign.LelloAppearance
import com.lelloman.lellodesign.LelloAppearanceSelector
import com.lelloman.lellodesign.LelloAvatar
import com.lelloman.lellodesign.LelloButton
import com.lelloman.lellodesign.LelloConfirmDialog
import com.lelloman.lellodesign.LelloDialog
import com.lelloman.lellodesign.LelloDimensions
import com.lelloman.lellodesign.LelloList
import com.lelloman.lellodesign.LelloLoader
import com.lelloman.lellodesign.LelloOutlinedButton
import com.lelloman.lellodesign.LelloSettingsSection
import com.lelloman.lellodesign.LelloTextButton
import com.lelloman.lellodesign.LelloTextField
import com.lelloman.lellodesign.LelloTextStyles
import com.lelloman.lellodesign.LelloTone
import com.lelloman.lellodesign.LocalLelloPalette
import com.lelloman.simpleai.R
import com.lelloman.simpleai.cloud.CloudEndpoint
import com.lelloman.simpleai.cloud.GatewayLoginActivity
import kotlinx.coroutines.launch

@Composable
fun SettingsScreen(
    viewModel: CapabilitiesViewModel,
    appearance: LelloAppearance,
    onAppearance: (LelloAppearance) -> Unit,
    onAbout: () -> Unit,
) {
    val context = LocalContext.current
    val state by viewModel.state.collectAsState()
    val signedIn by viewModel.gatewaySignedIn.collectAsState()
    val signingIn by viewModel.gatewaySigningIn.collectAsState()
    val account by viewModel.gatewayAccount.collectAsState()
    val authError by viewModel.gatewayAuthError.collectAsState()
    val endpoint by viewModel.cloudEndpoint.collectAsState()
    var cloudInfo by rememberSaveable { mutableStateOf(false) }
    var draft by rememberSaveable { mutableStateOf("") }
    var saveFailed by remember { mutableStateOf(false) }
    var saving by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    val openServerDialog = { draft = endpoint; saveFailed = false; cloudInfo = true }
    val openSignIn = { context.startActivity(Intent(context, GatewayLoginActivity::class.java)) }
    SimplePage {
        state.serviceError?.let {
            LelloAlert(stringResource(R.string.settings_service_problem), tone = LelloTone.Error) {
                Text(it)
                LelloOutlinedButton(onClick = viewModel::refreshCapabilities, Modifier.padding(top = LelloDimensions.space2)) { Text(stringResource(R.string.ui_retry_connection)) }
            }
        }
        LelloSettingsSection(stringResource(R.string.ui_cloud_ai)) {
            val rows = listOf<@Composable () -> Unit>(
                {
                    GatewayAccountRow(
                        signedIn = signedIn,
                        signingIn = signingIn,
                        username = account?.username,
                        server = endpoint,
                        onSignIn = openSignIn,
                        onSignOut = viewModel::signOutGateway,
                        onCancelSignIn = viewModel::cancelGatewaySignIn,
                        onConfigureServer = openServerDialog,
                    )
                },
                {
                    NavigationRow(stringResource(R.string.cloud_server_title),
                        endpoint.ifBlank { stringResource(R.string.settings_not_configured) }, openServerDialog)
                },
            )
            authError?.takeIf { !signingIn && (!signedIn || account?.username == null) }?.let {
                LelloAlert(title = stringResource(R.string.gateway_auth_error), tone = LelloTone.Error) { Text(it) }
            }
            LelloList(rows) { row -> row() }
            Text(stringResource(R.string.cloud_server_auth), style = LelloTextStyles.caption)
        }
        LelloSettingsSection(stringResource(R.string.settings_downloads)) {
            val rows = listOfNotNull<@Composable () -> Unit>(
                {
                    PanelRow {
                        RowText(stringResource(R.string.settings_mobile), stringResource(R.string.settings_mobile_hint), Modifier.weight(1f))
                        Switch(state.allowMeteredDownloads, viewModel::setAllowMeteredDownloads,
                            modifier = Modifier.semantics { contentDescription = context.getString(R.string.settings_mobile) })
                    }
                },
                state.storage?.let { storage ->
                    {
                        DetailRow(stringResource(R.string.settings_storage)) {
                            Text(stringResource(R.string.settings_storage_values, formatSize(storage.usedBytes), formatSize(storage.availableBytes)),
                                style = LelloTextStyles.timestamp)
                        }
                    }
                },
            )
            LelloList(rows) { row -> row() }
        }
        LelloSettingsSection(stringResource(R.string.settings_appearance)) {
            LelloList(listOf(appearance)) { current ->
                PanelRow {
                    RowText(stringResource(R.string.settings_theme), stringResource(when (current) {
                        LelloAppearance.Light -> R.string.settings_theme_light
                        LelloAppearance.Dark -> R.string.settings_theme_dark
                        LelloAppearance.System -> R.string.settings_theme_system
                    }), Modifier.weight(1f))
                    LelloAppearanceSelector(current, onAppearance)
                }
            }
        }
        LelloSettingsSection(stringResource(R.string.settings_help)) {
            LelloList(listOf(onAbout)) { open ->
                NavigationRow(stringResource(R.string.settings_about), stringResource(R.string.settings_about_hint), open)
            }
        }
    }
    if (cloudInfo) {
        val valid = draft.isBlank() || CloudEndpoint.chatUrl(draft) != null
        LelloDialog(
            onDismissRequest = { if (!saving) cloudInfo = false },
            confirmButton = {
                LelloButton(
                    onClick = {
                        saving = true
                        scope.launch {
                            try {
                                if (viewModel.saveCloudEndpoint(draft)) cloudInfo = false else saveFailed = true
                            } finally { saving = false }
                        }
                    },
                    enabled = valid && !saving,
                ) { Text(stringResource(R.string.cloud_server_save)) }
            },
            dismissButton = {
                LelloTextButton(onClick = { if (!saving) cloudInfo = false }, enabled = !saving) { Text(stringResource(R.string.cloud_server_cancel)) }
            },
            title = { Text(stringResource(R.string.cloud_server_title)) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(LelloDimensions.space3)) {
                    LelloTextField(
                        value = draft, onValueChange = { draft = it; saveFailed = false },
                        label = { Text(stringResource(R.string.cloud_server_url)) },
                        modifier = Modifier.fillMaxWidth(),
                        placeholder = { Text("https://ai.example.com") },
                        enabled = !saving, isError = !valid,
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                        supportingText = { Text(stringResource(if (valid) R.string.cloud_server_hint else R.string.cloud_server_invalid)) },
                    )
                    Text(stringResource(R.string.cloud_server_auth), style = LelloTextStyles.caption)
                    if (saveFailed) Text(stringResource(R.string.cloud_server_save_failed), style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.error)
                }
            },
        )
    }
}

/** The gateway account as the first row of the Cloud AI panel: who is signed in, and the actions for it. */
@Composable
private fun GatewayAccountRow(
    signedIn: Boolean,
    signingIn: Boolean,
    username: String?,
    server: String,
    onSignIn: () -> Unit,
    onSignOut: () -> Unit,
    onCancelSignIn: () -> Unit,
    onConfigureServer: () -> Unit,
) {
    Column(Modifier.fillMaxWidth().padding(LelloDimensions.space4), verticalArrangement = Arrangement.spacedBy(LelloDimensions.space3)) {
        when {
            signingIn -> {
                LelloLoader(stringResource(R.string.gateway_signing_in))
                Text(stringResource(R.string.gateway_signing_in_hint) + "\n" + stringResource(R.string.gateway_server_line, serverName(server)),
                    style = LelloTextStyles.caption)
                AccountActions {
                    LelloButton(onClick = onSignIn) { Text(stringResource(R.string.gateway_sign_in_again)) }
                    LelloTextButton(onClick = onCancelSignIn) { Text(stringResource(R.string.gateway_cancel_sign_in)) }
                }
            }
            signedIn -> {
                AccountHeader(username, username ?: stringResource(R.string.gateway_profile_unavailable),
                    stringResource(R.string.gateway_status_signed_in_server, serverName(server)))
                if (username == null) Text(stringResource(R.string.gateway_profile_unavailable_hint), style = LelloTextStyles.caption)
                // Kept inside this branch so that the question is gone once the account is.
                var confirmSignOut by rememberSaveable { mutableStateOf(false) }
                if (confirmSignOut) LelloConfirmDialog(
                    title = stringResource(R.string.gateway_sign_out_title),
                    confirmLabel = stringResource(R.string.gateway_sign_out),
                    dismissLabel = stringResource(R.string.ui_cancel),
                    onConfirm = { confirmSignOut = false; onSignOut() },
                    onDismiss = { confirmSignOut = false },
                ) { Text(stringResource(R.string.gateway_sign_out_body)) }
                AccountActions {
                    if (username == null) LelloButton(onClick = onSignIn) { Text(stringResource(R.string.gateway_sign_in_again)) }
                    LelloOutlinedButton(onClick = { confirmSignOut = true }) { Text(stringResource(R.string.gateway_sign_out)) }
                }
            }
            server.isBlank() -> {
                AccountHeader(null, stringResource(R.string.gateway_no_server_title), stringResource(R.string.gateway_no_server_hint))
                LelloButton(onClick = onConfigureServer) { Text(stringResource(R.string.gateway_configure_server)) }
            }
            else -> {
                AccountHeader(null, stringResource(R.string.gateway_status_signed_out),
                    stringResource(R.string.gateway_signed_out_hint) + "\n" + stringResource(R.string.gateway_server_line, serverName(server)))
                LelloButton(onClick = onSignIn) { Text(stringResource(R.string.gateway_sign_in)) }
            }
        }
    }
}

/** The avatar shows initials when there is a [username], and a plain person when nobody is known. */
@Composable
private fun AccountHeader(username: String?, title: String, detail: String) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(LelloDimensions.space4)) {
        LelloAvatar(username.orEmpty(), portrait = if (username != null) null else ({ UnknownPerson() }))
        RowText(title, detail, Modifier.weight(1f))
    }
}

/** Avatar content for an account without a known name, in place of the initials. */
@Composable
internal fun UnknownPerson() = Icon(Icons.Outlined.Person, null, Modifier.size(20.dp), tint = LocalLelloPalette.current["text-muted"])

@Composable
private fun AccountActions(content: @Composable FlowRowScope.() -> Unit) =
    FlowRow(horizontalArrangement = Arrangement.spacedBy(LelloDimensions.space2), content = content)

private fun serverName(endpoint: String): String {
    val trimmed = endpoint.trim()
    if (trimmed.isEmpty()) return trimmed
    return runCatching { android.net.Uri.parse(trimmed).host }.getOrNull()?.takeIf { it.isNotBlank() } ?: trimmed
}
