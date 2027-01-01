# RetinaAI Companion Baseline

The included debug APK is a test build for Android 8.0 and above. It accepts files through the system picker. It checks image dimensions and brightness and computes a local PDF SHA-256 fingerprint for comparison with the issuing workstation. The optional HTTPS link opens the system browser. No retinal model or database is installed on the device. The app requests no network permission.

Use only approved test files. A fingerprint match verifies the bytes against a trusted reference. It cannot verify the medical contents or professional identity. The launcher binds the desktop app to loopback. Do not expose Streamlit directly to the internet to connect a phone.

Open this folder as a Gradle project in Android Studio with JDK 17, Android SDK 35 and a compatible Gradle installation. With Gradle 8.9 installed, run `gradle :app:assembleDebug`. The bundled APK was assembled with Android build tools and a disposable signing key and checked with apksig. It has not been run on a phone or emulator. No private signing key or Gradle installation is supplied. A local rebuild uses your own debug key. Use a separately signed and reviewed build for any distribution.

Bundled test APK SHA-256
a918e06adcf228c4984cbeea6790ca9758c0b7b75dc60123a6ca390e5c74407c
