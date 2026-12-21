![Azahar Emulator](https://azahar-emu.org/resources/images/logo/azahar-name-and-logo.svg)

![Current Release](https://img.shields.io/github/v/release/azahar-emu/azahar?label=Current%20Release)
![Current Prerelease](https://img.shields.io/github/v/release/azahar-emu/azahar?include_prereleases&label=Current%20Prerelease)

![GitHub Downloads](https://img.shields.io/github/downloads/azahar-emu/azahar/total?logo=github&label=GitHub%20Downloads)
![Google Play Downloads](https://playbadges.pavi2410.com/badge/downloads?id=io.github.lime3ds.android&pretty&label=Play%20Store%20Downloads)
![Flathub Downloads](https://img.shields.io/flathub/downloads/org.azahar_emu.Azahar?logo=flathub&label=Flathub%20Downloads)
![CI Build Status](https://github.com/azahar-emu/azahar/actions/workflows/build.yml/badge.svg)

**Azahar** is a free and open-source high level Nintendo 3DS emulator for PC and mobile devices. Our goal is to give 3DS owners a place to enjoy their library of titles with improvements to the original hardware, such as higher resolutions, modern controllers or save states. The emulator also serves as a debugging hub for homebrew developers and as a research and preservation platform for the 3DS ecosystem.

The project continues the legacy of **Citra** and is actively developed by a community of contributors.

*Azahar is not affiliated with or endorsed by Nintendo.*

# Changes in This Fork / 本分支变更

**English**

This fork focuses on MediaTek Dimensity performance and convenience improvements while continuing to track upstream Azahar.

- Performance optimizations specifically targeted at MediaTek Dimensity series SoCs, including Dynarmic fastmem enabled by default on Android arm64 builds.
- Vulkan/Mali TBDR optimizations: synchronized pipeline caches with background save, full-width render areas with dynamic scissor, on-demand storage usage to restore AFBC/UBWC, optimized MSAA resolve and FSR fast paths, and direct 1:1 present copies.
- Graphics settings improvements: immediate refresh after changes, dependent FSR options disabled when unavailable or on OpenGL, and SwinIR no longer restricted by the FSR screen scope.
- Optional Vulkan FSR 1 (EASU) output upscaling for the final presented image (off by default), alongside the existing per-texture Texture Filter options.
- Experimental SwinIR-S x2 Transformer AI enhancement selectable as a Texture Filter (SwinIR 2x / 4x / 6x) (model bundled in the APK, Vulkan-only GPU inference via NCNN with FP16 storage; samples the high-resolution framebuffer to 240x400 with GPU downsample, runs asynchronously with multi-slot readback/upload staging, produces a 480x800 enhanced image and uses GPU scaling for 4x/6x output; FSR 1 can then upscale the full screen; disabled when Vulkan is unavailable).
- Improved and expanded Chinese translations.
- Integrated convenience features.
- This fork does not welcome any individual or organization using Claude models to perform any operations on this project.
- Roadmap: planned work and progress are tracked via [GitHub Issues](https://github.com/snnh/azahar-mali/issues) and [Releases](https://github.com/snnh/azahar-mali/releases).

**中文**

本分支专注于 MediaTek 天玑系列的性能优化与易用性改进，并持续跟进上游 Azahar 的更新。

- 专门针对 MediaTek 天玑系列 SoC 进行了性能优化，Android arm64 构建默认启用 Dynarmic fastmem。
- Vulkan/Mali TBDR 优化：管线缓存同步与后台保存、全幅 renderArea + dynamic scissor、按需启用 Storage 恢复 AFBC/UBWC、优化 MSAA resolve 与 FSR 快速路径、1:1 呈现直接使用 copy。
- 图形设置改进：修改后立即刷新显示，FSR 依赖项不可用或 OpenGL 下禁用，SwinIR 不再受 FSR 屏幕范围限制。
- 可选的 Vulkan FSR 1（EASU）最终输出超分辨率（默认关闭），与现有逐纹理 Texture Filter 共存。
- 实验性 SwinIR-S x2 Transformer AI 增强，作为“纹理滤镜”中的可选项（SwinIR 2x / 4x / 6x）（模型内置 APK，通过 NCNN Vulkan GPU 以 FP16 存储异步推理；高分辨率画面经 GPU 降采样为 240x400，异步多槽 staging 读回/上传，输出 480x800 增强画面，4x/6x 输出使用 GPU 放大；之后可由 FSR 1 做整屏上采样；Vulkan 不可用时不会开启）。
- 完善并扩充了中文翻译。
- 集成了便捷化功能。
- 本分支不欢迎任何使用 Claude 模型的个人或组织以任何形式对本项目进行操作。
- Roadmap：计划中的工作与进展将通过 [GitHub Issues](https://github.com/snnh/azahar-mali/issues) 和 [Releases](https://github.com/snnh/azahar-mali/releases) 持续更新。

## Download Variants / 下载版本

Android builds are available on the [Releases](https://github.com/snnh/azahar-mali/releases) page. Please choose the package that matches your device:

- **Standard / 通用版**: Recommended for all supported devices. Uses the generic ARMv8.2 build.
- **A720-tuned / A720 调度优化版**: Uses `-mtune=cortex-a720` scheduling. **Only compatible with MediaTek Dimensity 8400 and above, and Dimensity 9300 and above devices.** / **仅适配 MediaTek 天玑 8400 及以上和 9300 及以上机型。**

If you are unsure which package to choose, use the Standard build. / 如果不确定该选哪个版本，建议下载通用版。

Android arm64 builds enable Dynarmic fastmem by default. To build without it, set `CITRA_FASTMEM=0` in the Gradle environment or pass `-DCITRA_FASTMEM=OFF` to CMake. / Android arm64 构建默认启用 Dynarmic fastmem；如需关闭，请在 Gradle 环境设置 `CITRA_FASTMEM=0`，或在 CMake 配置时传入 `-DCITRA_FASTMEM=OFF`。

# Installation

### Windows

Azahar is available as both an installer and a zip archive.

Download the latest release in your preferred format from the [Releases](https://github.com/azahar-emu/azahar/releases) page.

If you are unsure of whether you want to use MSVC or MXE, use MXE.

---

### MacOS

To download a build that will work on all Macs, you can download the `macos-universal` build on the [Releases](https://github.com/azahar-emu/azahar/releases) page.

Alternatively, if you wish to download a build specifically for your Mac, you can choose either:

- `macos-arm64` for Apple Silicon Macs
- `macos-x86_64` for Intel Macs

---

### Android

There are two variants of Azahar available on Android, those being the Vanilla and Google Play builds.

The Vanilla build is technically superior, as it uses an alternative method of file management which is faster, but isn't permitted on the Google Play store.

For most users, we currently recommended downloading Azahar on Android via the Google Play Store for ease of accessibility:

<a href='https://play.google.com/store/apps/details?id=io.github.lime3ds.android'><img width='180' alt='Get it on Google Play' src='https://raw.githubusercontent.com/pioug/google-play-badges/06ccd9252af1501613da2ca28eaffe31307a4e6d/svg/English.svg'/></a>

Alternatively, you can install the app using Obtainium, allowing you to use the Vanilla variant:
1. Download and install Obtainium from [here](https://github.com/ImranR98/Obtainium/releases) (use the file named `app-release.apk`)
2. Open Obtainium and click 'Add App'
3. Type `https://github.com/azahar-emu/azahar` into the 'App Source URL' section
4. Click 'Add'
5. Click 'Install', and select the preferred variant

If you wish, you can also simply install the latest APK from the [Releases](https://github.com/azahar-emu/azahar/releases) page.

Keep in mind that you will not recieve automatic updates when installing via the APK.

---

### Linux

The recommended format for using Azahar on Linux is the Flatpak available on Flathub:

<a href='https://flathub.org/apps/org.azahar_emu.Azahar'><img width='180' alt='Download on Flathub' src='https://dl.flathub.org/assets/badges/flathub-badge-en.png'/></a>

Azahar is also available as an AppImage on the [Releases](https://github.com/azahar-emu/azahar/releases) page.

# Build instructions

Please refer this repository's [wiki](https://github.com/azahar-emu/azahar/wiki/Building-From-Source) for build instructions

# How can I contribute?

### Pull requests

If you want to implement a change and have the technical capability to do so, we would be happy to accept your contributions.

If you are contributing a new feature, it is highly suggested that you first make a Feature Request issue to discuss the addition before writing any code. This is to ensure that your time isn't wasted working on a feature which isn't deemed appropriate for the project.

After creating a pull request, please don't repeatedly merge `master` into your branch. A maintainer will update the branch for you if/ when it is appropriate to do so.

### Language translations

Additionally, we are accepting language translations on [Transifex](https://app.transifex.com/azahar/azahar). If you know a non-english language listed on our Transifex page, please feel free to contribute.

> [!NOTE]
> We are not currently accepting new languages for translation. Please do not request for new languages or language variants to be added.

### Compatibility reports

Even if you don't wish to contribute code or translations, you can help the project by reporting game compatibility data to our compatibility list.

To do so, simply read https://github.com/azahar-emu/compatibility-list/blob/master/CONTRIBUTING.md and follow the instructions.

Contributing compatibility data helps more accurately reflect the current capabilities of the emulator, so it would be highly appreciated if you could go through the reporting process after completing a game.

# Minimum requirements

Below are the minimum requirements to run Azahar:

### Desktop

```
Operating System: Windows 10 (64-bit), MacOS 13.4 (Ventura), or modern 64-bit Linux
CPU: x86-64/ARM64 CPU (Windows for ARM not supported).
     Single core performance higher than 1,800 on Passmark.
     SSE4.2 required on x86_64.
GPU: OpenGL 4.3 or Vulkan 1.1 support
Memory: 2GB of RAM. 4GB is recommended
```
### Android

```
Operating System: Android 10.0+ (64-bit)
CPU: Snapdragon 835 SoC or better
GPU: OpenGL ES 3.2 or Vulkan 1.1 support
Memory: 2GB of RAM. 4GB is recommended
```

# What's next?

We share public roadmaps for upcoming releases in the form of GitHub milestones.

You can find these at https://github.com/azahar-emu/azahar/milestones.

# Join the conversation

We have a community Discord server where you can chat about the project, keep up to date with the latest announcements, or coordinate emulator development.

Join at https://discord.gg/4ZjMpAp3M6
