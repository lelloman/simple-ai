package com.lelloman.simpleai.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Snackbar
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.lelloman.lellodesign.LelloConfirmDialog
import com.lelloman.lellodesign.LelloIconButton
import com.lelloman.lellodesign.LelloTextField
import com.lelloman.lellodesign.LocalLelloPalette
import com.lelloman.simpleai.R

/**
 * Language info for display.
 */
data class LanguageInfo(
    val code: String,
    val name: String,
    val isDownloaded: Boolean,
    val isDownloading: Boolean = false,
    val isBuiltIn: Boolean = false  // English is required
)

/**
 * Screen for managing translation languages.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TranslationLanguagesScreen(
    viewModel: CapabilitiesViewModel = viewModel(),
    onBack: () -> Unit
) {
    val strings = androidx.compose.ui.platform.LocalResources.current
    val state by viewModel.state.collectAsState()
    val downloadedLanguages = state.downloadedLanguages
    val downloadingLanguages = state.downloadingLanguages
    val languageDownloadError = state.languageDownloadErrors.entries.firstOrNull()
    var query by rememberSaveable { mutableStateOf("") }
    var deleteLanguage by remember { mutableStateOf<LanguageInfo?>(null) }
    val allLanguages = getLanguageInfoList(downloadedLanguages, downloadingLanguages)
    val matching = allLanguages.filter { languageMatches(it.code, it.name, query) }
    val downloaded = matching.filter { it.isDownloaded && !it.isBuiltIn }
    val available = matching.filter { !it.isDownloaded && !it.isBuiltIn }

    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(state.languageOperationError) {
        state.languageOperationError?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearLanguageOperationError()
        }
    }
    LaunchedEffect(languageDownloadError) {
        languageDownloadError?.let { error ->
            snackbarHostState.showSnackbar(strings.getString(R.string.ui_value_4, error.key, error.value))
            viewModel.clearLanguageDownloadError(error.key)
        }
    }

    deleteLanguage?.let { language ->
        LelloConfirmDialog(
            title = strings.getString(R.string.ui_delete, language.name),
            onDismiss = { deleteLanguage = null },
            confirmLabel = strings.getString(R.string.ui_delete_language_pack),
            onConfirm = { viewModel.deleteTranslationLanguage(language.code); deleteLanguage = null },
            dismissLabel = strings.getString(R.string.ui_cancel),
            danger = true,
        ) { Text(strings.getString(R.string.ui_apps_will_need_this_language_pack_downloaded_again_before_transla)) }
    }
    LaunchedEffect(state.languageOperationMessage) {
        state.languageOperationMessage?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearLanguageOperationMessage()
        }
    }

    val builtIn = allLanguages.first { it.isBuiltIn }
    val showBuiltIn = matching.any { it.isBuiltIn }
    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
        snackbarHost = {
            SnackbarHost(snackbarHostState) { Snackbar(it, shape = MaterialTheme.shapes.small) }
        }
    ) { innerPadding ->
        LazyPage(Modifier.padding(innerPadding), maxWidth = 720.dp) {
            item {
                LelloTextField(query, { query = it }, { Text(strings.getString(R.string.ui_search_languages)) }, Modifier.fillMaxWidth(),
                    leadingIcon = { Icon(painterResource(R.drawable.ic_search), null) },
                    trailingIcon = {
                        if (query.isNotEmpty()) LelloIconButton(onClick = { query = "" },
                            contentDescription = strings.getString(R.string.ui_clear)) { Icon(painterResource(R.drawable.ic_close), null) }
                    })
                if (matching.isEmpty()) Text(strings.getString(R.string.ui_no_languages_match_your_search),
                    Modifier.padding(top = 24.dp), style = MaterialTheme.typography.bodyLarge,
                    color = LocalLelloPalette.current["text-secondary"])
            }
            // On this device: English is built in, then downloaded packs
            val onDevice = (if (showBuiltIn) listOf(builtIn) else emptyList()) + downloaded
            if (onDevice.isNotEmpty()) {
                item {
                    ListSectionHeader(strings.getString(R.string.ui_downloaded),
                        meta = strings.getString(R.string.languages_count, onDevice.size))
                }
                panelItems(onDevice, key = { it.code }) { language ->
                    LanguageRow(language, onAction = { if (!language.isBuiltIn) deleteLanguage = language })
                }
            }
            if (available.isNotEmpty()) {
                item {
                    ListSectionHeader(strings.getString(R.string.ui_available),
                        meta = strings.getString(R.string.ui_language_pack_estimate,
                            formatSize(com.lelloman.simpleai.capability.CapabilityManager.TRANSLATION_LANGUAGE_SIZE)))
                }
                panelItems(available, key = { it.code }) { language ->
                    LanguageRow(language, onAction = { viewModel.downloadTranslationLanguage(language.code) })
                }
            }
        }
    }
}

@Composable
private fun LanguageRow(
    language: LanguageInfo,
    onAction: () -> Unit
) {
    val strings = androidx.compose.ui.platform.LocalResources.current
    val palette = LocalLelloPalette.current
    val nativeName = nativeLanguageName(language.code)
    val details = listOfNotNull(
        nativeName.takeUnless { it.equals(language.name, ignoreCase = true) },
        if (language.isBuiltIn) strings.getString(R.string.ui_built_in_no_download_needed) else null,
    )
    Row(
        modifier = Modifier.fillMaxWidth().heightIn(min = 60.dp).padding(start = 16.dp, end = 4.dp, top = 6.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        RowText(language.name, details.joinToString(" · ").ifEmpty { null }, Modifier.weight(1f))
        when {
            language.isDownloading -> {
                Box(Modifier.size(48.dp), contentAlignment = Alignment.Center) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(20.dp).semantics { contentDescription = strings.getString(R.string.ui_downloading_2, language.name) },
                        strokeWidth = 2.dp
                    )
                }
            }
            language.isBuiltIn -> Unit
            language.isDownloaded -> {
                LelloIconButton(onClick = onAction,
                    contentDescription = strings.getString(R.string.ui_delete_language_pack_2, language.name)) {
                    Icon(painterResource(R.drawable.ic_delete), null, tint = palette["text-secondary"])
                }
            }
            else -> {
                LelloIconButton(onClick = onAction,
                    contentDescription = strings.getString(R.string.ui_download_language_pack, language.name)) {
                    Icon(painterResource(R.drawable.ic_download), null, tint = MaterialTheme.colorScheme.primary)
                }
            }
        }
    }
}

/**
 * Get list of all supported languages with their info.
 */
private fun getLanguageInfoList(
    downloadedLanguages: Set<String>,
    downloadingLanguages: Set<String>
): List<LanguageInfo> {
    return com.lelloman.simpleai.translation.Language.entries.map { language ->
        val code = language.code
        LanguageInfo(
            code = code,
            name = language.displayName,
            isDownloaded = code in downloadedLanguages,
            isDownloading = code in downloadingLanguages,
            isBuiltIn = code == "en"
        )
    }.sortedWith(compareBy({ !it.isBuiltIn }, { !it.isDownloaded }, { it.name }))
}
