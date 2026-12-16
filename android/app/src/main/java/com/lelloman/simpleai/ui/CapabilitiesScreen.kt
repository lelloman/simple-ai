package com.lelloman.simpleai.ui

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import com.lelloman.lellodesign.LelloList
import com.lelloman.lellodesign.LelloSection
import com.lelloman.lellodesign.LelloStatus
import com.lelloman.lellodesign.LelloTone
import com.lelloman.lellodesign.LelloWorkspace
import com.lelloman.simpleai.R
import com.lelloman.simpleai.capability.CapabilityStatus
import com.lelloman.simpleai.model.LocalAIModel
import com.lelloman.simpleai.model.NluModel

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CapabilitiesScreen(
    viewModel: CapabilitiesViewModel,
    onNavigateToTranslationLanguages: () -> Unit,
    onOpenModel: (String) -> Unit
) {
    val state by viewModel.state.collectAsState()
    ModelsContent(state, onOpenModel, onNavigateToTranslationLanguages)
}

@Composable
internal fun ModelsContent(state: CapabilitiesState, onOpenModel: (String) -> Unit, onLanguages: () -> Unit, modifier: Modifier = Modifier) {
    LelloWorkspace(modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        LelloSection(stringResource(R.string.models_on_device), meta = stringResource(R.string.models_on_device_meta)) {
            LelloList(listOf("voice", "local")) { model ->
                if (model == "voice") ModelRow(stringResource(R.string.ui_voice_commands), state.voiceCommandsStatus,
                    state.downloadJobs[model], NluModel.SIZE_BYTES) { onOpenModel(model) }
                else ModelRow(stringResource(R.string.ui_local_ai), state.localAiStatus,
                    state.downloadJobs[model], LocalAIModel.SIZE_BYTES) { onOpenModel(model) }
            }
        }
        LelloSection(stringResource(R.string.models_translation)) {
            LelloList(listOf(state.downloadedLanguages.size)) { count ->
                NavigationRow(
                    stringResource(R.string.model_languages),
                    if (count == 0) stringResource(R.string.model_add_languages)
                    else stringResource(R.string.model_language_count, count),
                    onLanguages,
                )
            }
        }
    }
}

/** Status shown with a model: null while the model is simply not downloaded. A null [tone] is neutral. */
internal data class ModelStatus(val label: String, val tone: LelloTone?)

@Composable
internal fun modelStatus(status: CapabilityStatus, job: String?): ModelStatus? = when {
    status == CapabilityStatus.Ready || status == CapabilityStatus.Downloaded -> ModelStatus(stringResource(R.string.model_downloaded), LelloTone.Success)
    job == "ENQUEUED" || job == "BLOCKED" -> ModelStatus(stringResource(R.string.model_queued), null)
    status is CapabilityStatus.Downloading -> ModelStatus(stringResource(R.string.ui_downloading, (status.progress * 100).toInt()), LelloTone.Info)
    job == "CANCELLED" && status is CapabilityStatus.Error -> ModelStatus(stringResource(R.string.model_paused), LelloTone.Warning)
    status is CapabilityStatus.Error -> ModelStatus(stringResource(R.string.model_needs_attention), LelloTone.Error)
    status == CapabilityStatus.Checking || status == CapabilityStatus.Loading -> ModelStatus(stringResource(R.string.model_checking), null)
    else -> null
}

@Composable
private fun ModelRow(title: String, status: CapabilityStatus, job: String?, size: Long, onClick: () -> Unit) {
    val summary = modelStatus(status, job)
    NavigationRow(
        title,
        stringResource(R.string.model_download_size, formatSize(size)),
        onClick,
        status = summary?.let { { LelloStatus(it.label, tone = it.tone) } },
    )
}
