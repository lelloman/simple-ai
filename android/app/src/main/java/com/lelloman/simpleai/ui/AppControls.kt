package com.lelloman.simpleai.ui

import androidx.annotation.DrawableRes
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.lelloman.lellodesign.LelloDimensions
import com.lelloman.lellodesign.LelloTextStyles
import com.lelloman.lellodesign.LelloWorkspace
import com.lelloman.lellodesign.LocalLelloPalette

// Pieces that LelloDesign leaves to the app, built from its shapes, fills and text styles.

/** Width of a page of settings or details, gutters included. */
private val PageWidth: Dp = 720.dp

/** A scrolling page kept to a readable width. */
@Composable
internal fun SimplePage(content: @Composable ColumnScope.() -> Unit) = LelloWorkspace(
    Modifier.widthIn(max = PageWidth).fillMaxSize().verticalScroll(rememberScrollState()),
    content = content,
)

/**
 * `LelloWorkspace` for a lazy list: the same gutters as content padding, so rows scroll to the window's
 * edge. Items are not spaced; [panelItems] draws the panels and [ListSectionHeader] brings its own space.
 */
@Composable
internal fun LazyPage(modifier: Modifier = Modifier, maxWidth: Dp = Dp.Unspecified, content: LazyListScope.() -> Unit) {
    val wide = with(LocalDensity.current) { LocalWindowInfo.current.containerSize.width.toDp() } >= 760.dp
    val gutter = if (wide) LelloDimensions.workspaceGutter else LelloDimensions.workspaceGutterMobile
    LazyColumn(
        modifier.widthIn(max = maxWidth).fillMaxSize(),
        contentPadding = PaddingValues(
            start = gutter, end = gutter,
            top = if (wide) LelloDimensions.workspaceTop else LelloDimensions.workspaceGutterMobile,
            bottom = LelloDimensions.space6,
        ),
        content = content,
    )
}

/** Section title and caption for a lazy list, which cannot nest a `LelloSection`. */
@Composable
internal fun ListSectionHeader(title: String, meta: String? = null) {
    Column(
        Modifier.fillMaxWidth().padding(top = LelloDimensions.space6, bottom = LelloDimensions.space4),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Text(title, Modifier.semantics { heading() }, style = MaterialTheme.typography.titleLarge)
        if (meta != null) Text(meta, style = LelloTextStyles.caption)
    }
}

/**
 * `LelloList` for a lazy list: each record stays its own lazy item and draws its slice of one bordered
 * panel, so a long list is not composed at once.
 */
internal fun <T> LazyListScope.panelItems(records: List<T>, key: (T) -> Any, row: @Composable (T) -> Unit) =
    itemsIndexed(records, key = { _, record -> key(record) }) { index, record ->
        PanelSlice(first = index == 0, last = index == records.lastIndex) { row(record) }
    }

@Composable
private fun PanelSlice(first: Boolean, last: Boolean, content: @Composable () -> Unit) {
    val line = LocalLelloPalette.current["border-subtle"]
    val radius = LelloDimensions.radiusPanel
    val top = if (first) radius else 0.dp
    val bottom = if (last) radius else 0.dp
    Column(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(top, top, bottom, bottom))
            .background(MaterialTheme.colorScheme.surface)
            .drawWithContent {
                drawContent()
                // The outline of the whole panel; the part outside this slice is clipped away.
                val stroke = 1.dp.toPx()
                val corner = radius.toPx()
                val above = if (first) 0f else corner * 2
                val below = if (last) 0f else corner * 2
                clipRect {
                    drawRoundRect(
                        line,
                        Offset(stroke / 2, stroke / 2 - above),
                        Size(size.width - stroke, size.height - stroke + above + below),
                        CornerRadius(corner - stroke / 2),
                        Stroke(stroke),
                    )
                }
            },
    ) {
        content()
        if (!last) HorizontalDivider(color = line)
    }
}

/** A row title at weight 500 with an optional caption below it. */
@Composable
internal fun RowText(title: String, supporting: String?, modifier: Modifier = Modifier) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(title, style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium)
        if (supporting != null) Text(supporting, style = LelloTextStyles.caption)
    }
}

/**
 * A panel row that opens something. The whole row is the touch target and ends in a chevron, or in
 * [trailingIcon] when it does something other than open a page.
 */
@Composable
internal fun NavigationRow(
    title: String,
    supporting: String?,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    @DrawableRes trailingIcon: Int? = null,
    status: (@Composable () -> Unit)? = null,
) {
    PanelRow(modifier.clickable(role = Role.Button, onClick = onClick)) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(LelloDimensions.space1)) {
            RowText(title, supporting)
            status?.invoke()
        }
        val tint = LocalLelloPalette.current["text-muted"]
        if (trailingIcon != null) Icon(painterResource(trailingIcon), null, Modifier.size(20.dp), tint = tint)
        else Icon(Icons.AutoMirrored.Outlined.KeyboardArrowRight, null, Modifier.size(20.dp), tint = tint)
    }
}

/** The padding and minimum height shared by every row of a panel. */
@Composable
internal fun PanelRow(modifier: Modifier = Modifier, content: @Composable RowScope.() -> Unit) = Row(
    modifier.fillMaxWidth().heightIn(min = 56.dp).padding(horizontal = LelloDimensions.space4, vertical = LelloDimensions.space3),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(LelloDimensions.space4),
    content = content,
)

/** A label and its value. */
@Composable
internal fun DetailRow(label: String, value: @Composable () -> Unit) = PanelRow {
    Text(label, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium, color = LocalLelloPalette.current["text-secondary"])
    value()
}

/** Moves a text button left by its own padding, so its words line up with the text above it. */
internal fun Modifier.alignTextButton(): Modifier = offset(x = (-18).dp)
