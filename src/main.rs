#![warn(clippy::all, rust_2018_idioms)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() -> eframe::Result {
    env_logger::init();

    // Pick a reliable graphics backend per platform. On Windows DX12 is used
    // by default because Vulkan can present an empty black window on some
    // driver/GPU combinations. `WGPU_BACKEND` still overrides this choice.
    let mut wgpu_options = egui_wgpu::WgpuConfiguration::default();
    if std::env::var_os("WGPU_BACKEND").is_none()
        && let egui_wgpu::WgpuSetup::CreateNew(setup) = &mut wgpu_options.wgpu_setup
    {
        #[cfg(target_os = "windows")]
        {
            setup.instance_descriptor.backends =
                egui_wgpu::wgpu::Backends::DX12 | egui_wgpu::wgpu::Backends::GL;
        }
        #[cfg(target_os = "macos")]
        {
            setup.instance_descriptor.backends = egui_wgpu::wgpu::Backends::METAL;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            setup.instance_descriptor.backends =
                egui_wgpu::wgpu::Backends::VULKAN | egui_wgpu::wgpu::Backends::GL;
        }
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1240.0, 830.0])
            .with_min_inner_size([860.0, 600.0])
            .with_title("kirillify")
            .with_icon(
                eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png"))
                    .expect("Failed to load icon"),
            ),
        wgpu_options,
        ..Default::default()
    };
    eframe::run_native(
        "kirillify",
        native_options,
        Box::new(|cc| Ok(Box::new(kirillify::KirillifyApp::new(cc)))),
    )
}
