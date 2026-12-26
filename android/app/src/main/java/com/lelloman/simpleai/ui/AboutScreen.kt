package com.lelloman.simpleai.ui

import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalResources
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.res.stringResource
import com.lelloman.lellodesign.LelloDialog
import com.lelloman.lellodesign.LelloList
import com.lelloman.lellodesign.LelloSection
import com.lelloman.lellodesign.LelloTextButton
import com.lelloman.simpleai.BuildConfig
import com.lelloman.simpleai.R

@Composable
fun AboutScreen(@Suppress("UNUSED_PARAMETER") onBack: () -> Unit) {
    val context = LocalContext.current
    val resources = LocalResources.current
    val uri = LocalUriHandler.current
    var help by remember { mutableStateOf(false) }
    var licenses by remember { mutableStateOf(false) }
    val rows = listOf<@Composable () -> Unit>(
        { NavigationRow(stringResource(R.string.about_help), null, { help = true }, trailingIcon = R.drawable.ic_help) },
        {
            NavigationRow(stringResource(R.string.ui_support_and_issue_tracker), null,
                { uri.openUri("https://github.com/lelloman/simple-ai/issues") }, trailingIcon = R.drawable.ic_open_in_new)
        },
        {
            NavigationRow(stringResource(R.string.ui_copy_support_diagnostics), stringResource(R.string.about_diagnostics_hint), {
                context.getSystemService(android.content.ClipboardManager::class.java).setPrimaryClip(
                    android.content.ClipData.newPlainText("SimpleAI diagnostics", supportDiagnostics()))
                android.widget.Toast.makeText(context, resources.getString(R.string.ui_diagnostics_copied), android.widget.Toast.LENGTH_SHORT).show()
            }, trailingIcon = R.drawable.ic_copy)
        },
        { NavigationRow(stringResource(R.string.ui_model_and_library_licenses), null, { licenses = true }, trailingIcon = R.drawable.ic_license) },
    )
    SimplePage {
        LelloSection(stringResource(R.string.ui_simpleai), meta = stringResource(R.string.ui_version, BuildConfig.VERSION_NAME)) {
            Text(stringResource(R.string.about_summary), style = MaterialTheme.typography.bodyLarge)
        }
        LelloSection(stringResource(R.string.about_help_and_support)) { LelloList(rows) { row -> row() } }
    }
    if (help) InfoDialog(stringResource(R.string.about_help), stringResource(R.string.about_help_body)) { help = false }
    if (licenses) InfoDialog(stringResource(R.string.ui_model_and_library_licenses), stringResource(R.string.about_licenses)) { licenses = false }
}

/** Something to read, with nothing to confirm: its one button closes it. */
@Composable
private fun InfoDialog(title: String, body: String, onClose: () -> Unit) = LelloDialog(
    onDismissRequest = onClose,
    confirmButton = { LelloTextButton(onClose) { Text(stringResource(R.string.ui_close)) } },
    title = { Text(title) },
    text = { Text(body) },
)
