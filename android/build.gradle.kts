// Top-level build file where you can add configuration options common to all sub-projects/modules.
plugins {
    alias(libs.plugins.android.application) apply false
    id("com.android.library") version "9.5.3" apply false
    // AGP 9 compiles Kotlin itself (built-in Kotlin) with the Kotlin Gradle plugin
    // on this classpath: this line makes it the catalog's version, not AGP's.
    alias(libs.plugins.kotlin.jvm) apply false
    alias(libs.plugins.kotlin.compose) apply false
}