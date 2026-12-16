package com.lelloman.simpleai.ui

import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import com.lelloman.lellodesign.LelloAccount
import com.lelloman.lellodesign.LelloDestination
import com.lelloman.lellodesign.LelloMobileNavigation
import com.lelloman.lellodesign.LelloProductMark
import com.lelloman.lellodesign.LelloScaffold
import com.lelloman.simpleai.R

/**
 * The shared scaffold with SimpleAI's mark, destinations and account. A null [title] uses the label of
 * the selected destination; [onBack] marks a detail page, which hides the bottom navigation.
 */
@Composable
internal fun AppShell(
    title: String?,
    selectedId: String,
    signedIn: Boolean,
    username: String?,
    onBack: (() -> Unit)?,
    onAccount: () -> Unit,
    onNavigate: (String) -> Unit,
    content: @Composable (PaddingValues) -> Unit,
) {
    val tabs = listOf(
        LelloDestination("models", stringResource(R.string.nav_models)) { Icon(painterResource(R.drawable.ic_nav_models), null) },
        LelloDestination("translate", stringResource(R.string.nav_translate)) { Icon(painterResource(R.drawable.ic_nav_translate), null) },
        LelloDestination("apps", stringResource(R.string.nav_apps)) { Icon(painterResource(R.drawable.ic_nav_apps), null) },
        LelloDestination("settings", stringResource(R.string.nav_settings)) { Icon(Icons.Outlined.Settings, null) },
    )
    LelloScaffold(
        productName = stringResource(R.string.app_name),
        title = title ?: tabs.first { it.id == selectedId }.label,
        destinations = tabs,
        selectedId = selectedId,
        mobileNavigation = LelloMobileNavigation.Bottom,
        bottomDestinations = if (onBack == null) tabs else emptyList(),
        onBack = onBack,
        logo = { LelloProductMark { Icon(painterResource(R.drawable.ic_brand_symbol), null) } },
        account = { compact ->
            val label = when {
                !signedIn -> stringResource(R.string.gateway_status_signed_out)
                else -> username ?: stringResource(R.string.gateway_signed_in)
            }
            LelloAccount(label, onClick = onAccount, compact = compact, portrait = if (username != null) null else ({ UnknownPerson() }))
        },
        onNavigate = onNavigate,
        content = content,
    )
}
