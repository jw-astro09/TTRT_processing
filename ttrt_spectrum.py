from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np


HYDROGEN_LINE_HZ = 1_420_405_751.77
SPEED_OF_LIGHT_KMS = 299_792.458
DLL_DIRECTORY_HANDLES: list[object] = []


@dataclass(frozen=True)
class ReceiverSettings:
    center_hz: float = HYDROGEN_LINE_HZ
    sample_rate_hz: float = 2_400_000.0
    gain_db: float = 10.0
    ppm: int = 0
    fft_size: int = 4096
    samples_per_read: int = 262_144
    integration_seconds: float = 5.0


@dataclass
class SpectrumFrame:
    frequencies_hz: np.ndarray
    power_db: np.ndarray
    total_power_db: float
    timestamp: datetime
    clip_fraction: float = 0.0
    sample_shortfall: int = 0


def radio_velocity_kms(frequency_hz: float) -> float:
    """Radio-definition radial velocity relative to the H I rest frequency."""
    return SPEED_OF_LIGHT_KMS * (HYDROGEN_LINE_HZ - frequency_hz) / HYDROGEN_LINE_HZ


def broad_line_candidate(frequencies_hz: np.ndarray, power_db: np.ndarray) -> tuple[int, float]:
    """Find a broad peak while suppressing narrow-bin RFI and band-edge artifacts."""
    count = power_db.size
    width = max(11, int(round(count * 60_000 / max(frequencies_hz[-1] - frequencies_hz[0], 1))))
    if width % 2 == 0:
        width += 1
    kernel = np.ones(width, dtype=np.float64) / width
    broad = np.convolve(power_db, kernel, mode="same")
    usable = np.ones(count, dtype=bool)
    edge = max(width, count // 20)
    usable[:edge] = False
    usable[-edge:] = False
    index = int(np.argmax(np.where(usable, broad, -np.inf)))
    noise = float(np.std(broad[usable] - np.median(broad[usable])))
    contrast = float((broad[index] - np.median(broad[usable])) / max(noise, 1e-6))
    return index, contrast


def detect_narrow_rfi(power_db: np.ndarray) -> np.ndarray:
    """Flag narrow positive spikes relative to a local broad background."""
    width = 31
    background = np.convolve(power_db, np.ones(width) / width, mode="same")
    residual = power_db - background
    interior = residual[width:-width]
    median = float(np.median(interior))
    mad = float(np.median(np.abs(interior - median)))
    threshold = median + max(3.0, 8.0 * 1.4826 * mad)
    mask = residual > threshold
    mask[:width] = False
    mask[-width:] = False
    return mask


def calculate_spectrum(
    samples: np.ndarray,
    settings: ReceiverSettings,
    remove_dc: bool = True,
    smooth_bins: int = 9,
) -> SpectrumFrame:
    """Convert complex IQ samples into an averaged power spectrum."""
    iq = np.asarray(samples, dtype=np.complex64)
    if iq.size < settings.fft_size:
        raise ValueError("FFT 크기보다 많은 IQ 샘플이 필요합니다.")

    if remove_dc:
        iq = iq - np.mean(iq)

    total_power_db = float(10.0 * np.log10(np.mean(np.abs(iq) ** 2) + 1e-20))
    clip_fraction = float(np.mean((np.abs(iq.real) >= 0.995) | (np.abs(iq.imag) >= 0.995)))
    block_count = iq.size // settings.fft_size
    blocks = iq[: block_count * settings.fft_size].reshape(block_count, settings.fft_size)
    window = np.hanning(settings.fft_size).astype(np.float32)
    transformed = np.fft.fftshift(np.fft.fft(blocks * window, axis=1), axes=1)
    normalization = max(float(np.sum(window) ** 2), 1e-20)
    power = np.mean(np.abs(transformed) ** 2 / normalization, axis=0)
    power_db = 10.0 * np.log10(power + 1e-20)

    if remove_dc:
        middle = settings.fft_size // 2
        power_db[middle - 1 : middle + 2] = np.interp(
            np.arange(middle - 1, middle + 2),
            [middle - 3, middle + 3],
            [power_db[middle - 3], power_db[middle + 3]],
        )

    if smooth_bins > 1:
        kernel = np.ones(smooth_bins, dtype=np.float64) / smooth_bins
        power_db = np.convolve(power_db, kernel, mode="same")
        edge = smooth_bins // 2
        power_db[:edge] = power_db[edge]
        power_db[-edge:] = power_db[-edge - 1]

    offsets = np.fft.fftshift(np.fft.fftfreq(settings.fft_size, 1 / settings.sample_rate_hz))
    return SpectrumFrame(
        frequencies_hz=settings.center_hz + offsets,
        power_db=power_db,
        total_power_db=total_power_db,
        timestamp=datetime.now(),
        clip_fraction=clip_fraction,
        sample_shortfall=max(0, settings.samples_per_read - iq.size),
    )


class SimulatedSource:
    """Produces changing IQ data for UI testing without an SDR."""

    def __init__(self, settings: ReceiverSettings):
        self.settings = settings
        self.rng = np.random.default_rng()
        self.started = time.monotonic()

    def read_samples(self, count: int) -> np.ndarray:
        n = int(count)
        fft_size = self.settings.fft_size
        blocks = max(1, n // fft_size)
        elapsed = time.monotonic() - self.started
        frequency_axis = np.fft.fftfreq(fft_size, 1 / self.settings.sample_rate_hz)

        # A broad, multi-component mock H I feature plus a slowly moving narrow interferer.
        line = (
            2.8 * np.exp(-0.5 * ((frequency_axis + 180_000) / 105_000) ** 2)
            + 1.5 * np.exp(-0.5 * ((frequency_axis - 90_000) / 70_000) ** 2)
        )
        envelope = np.sqrt(1.0 + line * (0.88 + 0.12 * math.sin(elapsed / 8)))
        moving_tone_hz = 620_000 + 35_000 * math.sin(elapsed / 5)
        output = np.empty(blocks * fft_size, dtype=np.complex64)
        t = np.arange(fft_size) / self.settings.sample_rate_hz

        for index in range(blocks):
            noise_spectrum = (
                self.rng.normal(size=fft_size) + 1j * self.rng.normal(size=fft_size)
            ) * envelope
            colored_noise = np.fft.ifft(noise_spectrum)
            phase = self.rng.uniform(0, 2 * np.pi)
            tone = 0.004 * np.exp(2j * np.pi * moving_tone_hz * t + 1j * phase)
            output[index * fft_size : (index + 1) * fft_size] = colored_noise + tone

        time.sleep(0.12)
        return output[:n]

    def close(self) -> None:
        return None


class RtlSdrSource:
    def __init__(self, settings: ReceiverSettings):
        self.settings = settings
        self.device = None
        self.actual_gain_db = settings.gain_db
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            app_dir = Path(__file__).resolve().parent
            for candidate in (app_dir, app_dir / "rtl-sdr", app_dir / "bin"):
                if candidate.is_dir():
                    try:
                        DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(candidate)))
                    except OSError:
                        pass
        try:
            from rtlsdr import RtlSdr
        except Exception as exc:
            raise RuntimeError(
                "RTL-SDR 라이브러리를 불러오지 못했습니다. librtlsdr.dll과 Zadig 드라이버를 "
                "설치한 뒤 다시 실행하거나 시뮬레이션 모드를 사용하세요.\n\n"
                f"세부 오류: {exc}"
            ) from exc

        self.RtlSdr = RtlSdr
        try:
            self._open()
        except Exception as exc:
            try:
                self.device.close()
            except Exception:
                pass
            raise RuntimeError(
                "RTL-SDR를 열지 못했습니다. 장치 연결, Zadig의 WinUSB 드라이버, 다른 SDR "
                "프로그램의 장치 사용 여부를 확인하세요.\n\n"
                f"세부 오류: {exc}"
            ) from exc

    def _open(self) -> None:
        self.device = self.RtlSdr()
        self.device.sample_rate = self.settings.sample_rate_hz
        self.device.center_freq = self.settings.center_hz
        if self.device.freq_correction != self.settings.ppm:
            self.device.freq_correction = self.settings.ppm
        try:
            gains = self.device.valid_gains_db
        except Exception:
            gains = []
        if gains:
            self.actual_gain_db = min(gains, key=lambda value: abs(value - self.settings.gain_db))
        self.device.gain = self.actual_gain_db

    def read_samples(self, count: int) -> np.ndarray:
        return np.asarray(self.device.read_samples(int(count)), dtype=np.complex64)

    def reconnect(self) -> None:
        try:
            self.close()
        except Exception:
            pass
        time.sleep(0.5)
        self._open()

    def close(self) -> None:
        if self.device is not None:
            self.device.close()
            self.device = None


class AcquisitionWorker(threading.Thread):
    def __init__(
        self,
        source,
        settings: ReceiverSettings,
        output_queue: queue.Queue,
        stop_event: threading.Event,
    ):
        super().__init__(daemon=True)
        self.source = source
        self.settings = settings
        self.output_queue = output_queue
        self.stop_event = stop_event

    def run(self) -> None:
        averaged_linear: Optional[np.ndarray] = None
        previous_time: Optional[float] = None
        try:
            consecutive_errors = 0
            while not self.stop_event.is_set():
                try:
                    samples = self.source.read_samples(self.settings.samples_per_read)
                    consecutive_errors = 0
                except Exception:
                    consecutive_errors += 1
                    if consecutive_errors > 3 or not hasattr(self.source, "reconnect"):
                        raise
                    self._put_latest(("notice", f"SDR 재연결 시도 {consecutive_errors}/3"))
                    self.source.reconnect()
                    continue
                frame = calculate_spectrum(samples, self.settings)
                now = time.monotonic()
                current_linear = 10.0 ** (frame.power_db / 10.0)
                if averaged_linear is None:
                    averaged_linear = current_linear
                else:
                    elapsed = max(now - (previous_time or now), 0.01)
                    alpha = 1.0 - math.exp(-elapsed / max(self.settings.integration_seconds, 0.1))
                    averaged_linear = alpha * current_linear + (1.0 - alpha) * averaged_linear
                previous_time = now
                frame.power_db = 10.0 * np.log10(averaged_linear + 1e-20)
                self._put_latest(("frame", frame))
        except Exception as exc:
            if not self.stop_event.is_set():
                self._put_latest(("error", str(exc)))
        finally:
            try:
                self.source.close()
            except Exception:
                pass
            self._put_latest(("stopped", None))

    def _put_latest(self, item) -> None:
        try:
            self.output_queue.put_nowait(item)
        except queue.Full:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                pass
            self.output_queue.put_nowait(item)


class SpectrumApp:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        from matplotlib import rcParams
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.root.title("TTRT 실시간 중성수소선 관측기")
        self.root.geometry("1280x820")
        self.root.minsize(1000, 680)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
        rcParams["axes.unicode_minus"] = False

        self.queue: queue.Queue = queue.Queue(maxsize=3)
        self.stop_event: Optional[threading.Event] = None
        self.worker: Optional[AcquisitionWorker] = None
        self.latest_frame: Optional[SpectrumFrame] = None
        self.baseline: Optional[np.ndarray] = None
        self.waterfall: Optional[np.ndarray] = None
        self.baseline_started: Optional[float] = None
        self.baseline_linear_frames: list[np.ndarray] = []
        self.recording = False
        self.recording_path: Optional[Path] = None
        self.recording_rows: list[list[object]] = []
        self.recording_sum_linear: Optional[np.ndarray] = None
        self.recording_count = 0
        self.last_recorded_monotonic = 0.0
        self.recording_full_handle = None
        self.recording_full_writer = None
        self.recording_full_path: Optional[Path] = None
        self.recording_metadata_path: Optional[Path] = None
        self.recording_baseline_path: Optional[Path] = None
        self.recording_metadata: dict[str, object] = {}
        self.started_monotonic: Optional[float] = None

        self.mode_var = tk.StringVar(value="시뮬레이션")
        self.center_var = tk.StringVar(value=f"{HYDROGEN_LINE_HZ / 1e6:.6f}")
        self.rate_var = tk.StringVar(value="2.4")
        self.gain_var = tk.StringVar(value="10")
        self.ppm_var = tk.StringVar(value="0")
        self.integration_var = tk.StringVar(value="5")
        self.target_var = tk.StringVar(value="은하 중심")
        self.phase_var = tk.StringVar(value="ON(대상)")
        self.azimuth_var = tk.StringVar(value="")
        self.elevation_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="대기 중")
        self.power_var = tk.StringVar(value="전체 전력: -- dB")
        self.peak_var = tk.StringVar(value="수소선 후보: -- MHz")
        self.signal_var = tk.StringVar(value="판정: 기준선 측정 전")
        self.quality_var = tk.StringVar(value="입력 품질: --")
        self.baseline_var = tk.StringVar(value="기준선: 사용 안 함")

        style = ttk.Style()
        style.configure("Title.TLabel", font=("Malgun Gothic", 17, "bold"))
        style.configure("Metric.TLabel", font=("Malgun Gothic", 11, "bold"))
        style.configure("Start.TButton", font=("Malgun Gothic", 11, "bold"), padding=8)

        header = ttk.Frame(root, padding=(14, 10))
        header.pack(fill="x")
        ttk.Label(header, text="TTRT 실시간 중성수소선 관측기", style="Title.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.status_var, style="Metric.TLabel").pack(side="right")

        controls = ttk.LabelFrame(root, text="수신 설정", padding=10)
        controls.pack(fill="x", padx=14, pady=(0, 8))

        fields = [
            ("입력", self.mode_var, ["시뮬레이션", "RTL-SDR 실장비"]),
            ("중심 주파수 (MHz)", self.center_var, None),
            ("샘플레이트 (MS/s)", self.rate_var, ["1.024", "2.0", "2.4"]),
            ("SDR 이득 (dB)", self.gain_var, None),
            ("주파수 보정 (ppm)", self.ppm_var, None),
            ("적분 시간 (초)", self.integration_var, ["1", "5", "10", "30"]),
        ]
        for column, (label, variable, values) in enumerate(fields):
            group = ttk.Frame(controls)
            group.grid(row=0, column=column, padx=5, sticky="ew")
            ttk.Label(group, text=label).pack(anchor="w")
            if values:
                widget = ttk.Combobox(group, textvariable=variable, values=values, state="readonly", width=18)
            else:
                widget = ttk.Entry(group, textvariable=variable, width=18)
            widget.pack(fill="x")
            controls.columnconfigure(column, weight=1)

        buttons = ttk.Frame(controls)
        buttons.grid(row=1, column=0, columnspan=6, sticky="ew", pady=(10, 0))
        self.start_button = ttk.Button(buttons, text="관측 시작", command=self.start, style="Start.TButton")
        self.start_button.pack(side="left", padx=(0, 6))
        self.stop_button = ttk.Button(buttons, text="정지", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=6)
        ttk.Button(buttons, text="빈 하늘 기준선 10초 측정", command=self.capture_baseline).pack(side="left", padx=6)
        ttk.Button(buttons, text="기준선 해제", command=self.clear_baseline).pack(side="left", padx=6)
        ttk.Button(buttons, text="현재 스펙트럼 CSV 저장", command=self.save_csv).pack(side="left", padx=6)
        self.record_button = ttk.Button(buttons, text="관측 기록 시작", command=self.toggle_recording)
        self.record_button.pack(side="left", padx=6)

        target_group = ttk.Frame(controls)
        target_group.grid(row=2, column=0, columnspan=6, sticky="w", pady=(8, 0))
        ttk.Label(target_group, text="관측 대상").pack(side="left")
        ttk.Combobox(
            target_group, textvariable=self.target_var,
            values=["빈 하늘", "은하 중심", "은하면", "태양", "기타"],
            state="readonly", width=14
        ).pack(side="left", padx=8)
        ttk.Label(target_group, text="단계").pack(side="left", padx=(12, 0))
        ttk.Combobox(
            target_group, textvariable=self.phase_var,
            values=["OFF(빈 하늘)", "ON(대상)"], state="readonly", width=13
        ).pack(side="left", padx=6)
        ttk.Label(target_group, text="방위각(°)").pack(side="left", padx=(12, 0))
        ttk.Entry(target_group, textvariable=self.azimuth_var, width=7).pack(side="left", padx=4)
        ttk.Label(target_group, text="고도(°)").pack(side="left", padx=(8, 0))
        ttk.Entry(target_group, textvariable=self.elevation_var, width=7).pack(side="left", padx=4)

        metrics = ttk.Frame(root, padding=(14, 2))
        metrics.pack(fill="x")
        ttk.Label(metrics, textvariable=self.power_var, style="Metric.TLabel").pack(side="left")
        ttk.Label(metrics, textvariable=self.peak_var, style="Metric.TLabel").pack(side="left", padx=30)
        ttk.Label(metrics, textvariable=self.signal_var, style="Metric.TLabel").pack(side="left", padx=10)
        ttk.Label(metrics, textvariable=self.quality_var).pack(side="right", padx=(10, 0))
        ttk.Label(metrics, textvariable=self.baseline_var).pack(side="right")

        figure = Figure(figsize=(11, 6.5), dpi=100, constrained_layout=True)
        self.spectrum_ax = figure.add_subplot(2, 1, 1)
        self.waterfall_ax = figure.add_subplot(2, 1, 2)
        self.spectrum_line, = self.spectrum_ax.plot([], [], color="#00A6D6", linewidth=1.25)
        self.rfi_points = self.spectrum_ax.scatter([], [], color="#D62728", marker="x", s=28, label="좁은 RFI 후보")
        self.reference_line = self.spectrum_ax.axvline(
            HYDROGEN_LINE_HZ / 1e6, color="#E24A33", linestyle="--", linewidth=1, label="중성수소 정지 주파수"
        )
        self.spectrum_ax.set_title("실시간 전력 스펙트럼")
        self.spectrum_ax.set_ylabel("상대 전력 (dB)")
        self.spectrum_ax.grid(alpha=0.25)
        self.spectrum_ax.legend(loc="upper right")

        self.waterfall_image = self.waterfall_ax.imshow(
            np.zeros((180, 4096)), aspect="auto", origin="upper", cmap="viridis",
            extent=[1419.2, 1421.6, 180, 0], interpolation="nearest"
        )
        self.waterfall_ax.set_title("워터폴 — 새 데이터가 위쪽에 추가됩니다")
        self.waterfall_ax.set_xlabel("주파수 (MHz)")
        self.waterfall_ax.set_ylabel("최근 측정 순서")

        canvas_frame = ttk.Frame(root)
        canvas_frame.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.canvas = FigureCanvasTkAgg(figure, master=canvas_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, canvas_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill="x")

        help_text = (
            "사용법: 시뮬레이션으로 화면을 확인한 뒤 실장비로 전환하세요. "
            "빈 하늘을 측정해 '현재 기준선으로 설정'을 누르면 천체 방향과의 차이가 더 잘 보입니다."
        )
        ttk.Label(root, text=help_text, padding=(14, 4), wraplength=1150).pack(fill="x")
        self.root.after(100, self.poll_queue)

    def get_settings(self) -> ReceiverSettings:
        try:
            center_hz = float(self.center_var.get()) * 1e6
            sample_rate_hz = float(self.rate_var.get()) * 1e6
            gain_db = float(self.gain_var.get())
            ppm = float(self.ppm_var.get())
            integration_seconds = float(self.integration_var.get())
        except ValueError as exc:
            raise ValueError("주파수, 샘플레이트, 이득, ppm 및 적분 시간에는 숫자를 입력하세요.") from exc
        if not ppm.is_integer() or not -(2**31) <= ppm < 2**31:
            raise ValueError("주파수 보정(ppm)은 정수로 입력하세요. 예: 0, 1, -2")
        if not 0 <= gain_db <= 50:
            raise ValueError("SDR 이득은 0~50dB 범위로 입력하세요.")
        if not 0.1 <= integration_seconds <= 120:
            raise ValueError("적분 시간은 0.1~120초 범위로 입력하세요.")
        return ReceiverSettings(
            center_hz=center_hz,
            sample_rate_hz=sample_rate_hz,
            gain_db=gain_db,
            ppm=int(ppm),
            integration_seconds=integration_seconds,
        )

    def start(self) -> None:
        from tkinter import messagebox

        if self.worker and self.worker.is_alive():
            return
        try:
            settings = self.get_settings()
            if self.mode_var.get() == "RTL-SDR 실장비":
                source = RtlSdrSource(settings)
                self.gain_var.set(f"{source.actual_gain_db:g}")
                mode_name = "실장비"
            else:
                source = SimulatedSource(settings)
                mode_name = "시뮬레이션"
        except Exception as exc:
            messagebox.showerror("관측을 시작할 수 없음", str(exc))
            self.status_var.set("연결 오류")
            return

        self.baseline = None
        self.baseline_started = None
        self.baseline_linear_frames.clear()
        self.waterfall = None
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.stop_event = threading.Event()
        self.worker = AcquisitionWorker(source, settings, self.queue, self.stop_event)
        self.worker.start()
        self.started_monotonic = time.monotonic()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_var.set(f"● {mode_name} 수신 중")

    def stop(self) -> None:
        if self.stop_event:
            self.stop_event.set()
        if self.recording:
            self.finish_recording()
        self.start_button.configure(state="disabled" if self.worker and self.worker.is_alive() else "normal")
        self.stop_button.configure(state="disabled")
        self.status_var.set("정지 중…" if self.worker and self.worker.is_alive() else "정지됨")

    def capture_baseline(self) -> None:
        if self.latest_frame is None:
            self.baseline_var.set("기준선: 먼저 관측을 시작하세요")
            return
        self.baseline_started = time.monotonic()
        self.baseline_linear_frames = []
        self.phase_var.set("OFF(빈 하늘)")
        self.baseline_var.set("기준선: 10초 측정 중…")

    def clear_baseline(self) -> None:
        self.baseline = None
        self.baseline_started = None
        self.baseline_linear_frames.clear()
        self.waterfall = None
        self.baseline_var.set("기준선: 사용 안 함")
        self.signal_var.set("판정: 기준선 측정 전")

    def poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "frame":
                    self.update_plot(payload)
                elif kind == "stopped":
                    self.worker = None
                    self.stop_event = None
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.status_var.set("정지됨")
                elif kind == "notice":
                    self.status_var.set(str(payload))
                else:
                    from tkinter import messagebox
                    self.stop()
                    messagebox.showerror("수신 오류", payload)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_queue)

    def update_plot(self, frame: SpectrumFrame) -> None:
        self.latest_frame = frame
        frequencies_mhz = frame.frequencies_hz / 1e6

        if self.baseline_started is not None:
            self.baseline_linear_frames.append(10.0 ** (frame.power_db / 10.0))
            elapsed = time.monotonic() - self.baseline_started
            if elapsed >= 10.0 and self.baseline_linear_frames:
                baseline_linear = np.mean(self.baseline_linear_frames, axis=0)
                self.baseline = 10.0 * np.log10(baseline_linear + 1e-20)
                self.baseline_started = None
                self.baseline_linear_frames.clear()
                self.waterfall = None
                self.baseline_var.set("기준선: 10초 평균 적용 중")
                self.phase_var.set("ON(대상)")
            else:
                self.baseline_var.set(f"기준선: 측정 중 {elapsed:.1f}/10초")

        displayed = frame.power_db.copy()
        ylabel = "상대 전력 (dB)"
        if self.baseline is not None and self.baseline.shape == displayed.shape:
            displayed = displayed - self.baseline
            ylabel = "기준선 대비 변화 (dB)"

        self.spectrum_line.set_data(frequencies_mhz, displayed)
        self.reference_line.set_xdata([HYDROGEN_LINE_HZ / 1e6, HYDROGEN_LINE_HZ / 1e6])
        self.spectrum_ax.set_xlim(float(frequencies_mhz[0]), float(frequencies_mhz[-1]))
        low, high = np.percentile(displayed, [2, 99.5])
        margin = max(1.0, (high - low) * 0.15)
        self.spectrum_ax.set_ylim(float(low - margin), float(high + margin))
        self.spectrum_ax.set_ylabel(ylabel)
        rfi_mask = detect_narrow_rfi(displayed)
        self.rfi_points.set_offsets(np.column_stack((frequencies_mhz[rfi_mask], displayed[rfi_mask])))

        if self.waterfall is None or self.waterfall.shape[1] != displayed.size:
            self.waterfall = np.tile(displayed, (180, 1))
        else:
            self.waterfall[1:] = self.waterfall[:-1]
            self.waterfall[0] = displayed
        self.waterfall_image.set_data(self.waterfall)
        self.waterfall_image.set_extent([frequencies_mhz[0], frequencies_mhz[-1], 180, 0])
        vmin, vmax = np.percentile(self.waterfall, [5, 99.5])
        if vmax <= vmin:
            vmax = vmin + 1
        self.waterfall_image.set_clim(float(vmin), float(vmax))

        peak_index, candidate_snr = broad_line_candidate(frame.frequencies_hz, displayed)
        candidate_velocity = radio_velocity_kms(frame.frequencies_hz[peak_index])
        self.power_var.set(f"전체 전력: {frame.total_power_db:.1f} dB")
        self.peak_var.set(
            f"수소선 후보: {frequencies_mhz[peak_index]:.6f} MHz  "
            f"({candidate_velocity:+.0f} km/s)"
        )
        if self.baseline is None:
            verdict = "판정: 기준선 측정 전"
        elif candidate_snr >= 6:
            verdict = f"판정: 검출 후보 (지표 {candidate_snr:.1f})"
        elif candidate_snr >= 3:
            verdict = f"판정: 약한 후보 (지표 {candidate_snr:.1f})"
        else:
            verdict = f"판정: 뚜렷하지 않음 (지표 {candidate_snr:.1f})"
        self.signal_var.set(verdict)

        rfi_count = int(np.count_nonzero(rfi_mask))
        if frame.clip_fraction >= 0.001:
            quality = f"입력 품질: 포화 경고 {frame.clip_fraction * 100:.2f}%"
        elif frame.sample_shortfall > 0:
            quality = f"입력 품질: 샘플 {frame.sample_shortfall}개 부족"
        elif rfi_count > 0:
            quality = f"입력 품질: 정상 · RFI 후보 {rfi_count}채널"
        else:
            quality = "입력 품질: 정상"
        self.quality_var.set(quality)

        self.record_frame(frame, peak_index, candidate_snr, rfi_count)

        elapsed_text = ""
        if self.started_monotonic is not None:
            seconds = int(time.monotonic() - self.started_monotonic)
            elapsed_text = f" · {seconds // 60:02d}:{seconds % 60:02d}"
        mode_name = "실장비" if self.mode_var.get() == "RTL-SDR 실장비" else "시뮬레이션"
        self.status_var.set(f"● {mode_name} 수신 중{elapsed_text}")
        self.canvas.draw_idle()

    def toggle_recording(self) -> None:
        from tkinter import filedialog, messagebox

        if self.recording:
            self.finish_recording()
            return
        if self.latest_frame is None:
            messagebox.showinfo("기록을 시작할 수 없음", "먼저 관측을 시작하세요.")
            return
        try:
            settings = self.get_settings()
        except ValueError as exc:
            messagebox.showerror("관측 설정 오류", str(exc))
            return
        safe_target = self.target_var.get().replace(" ", "_")
        initial = f"TTRT_{safe_target}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        filename = filedialog.asksaveasfilename(
            title="관측 기록 파일 이름 지정",
            defaultextension=".csv",
            initialfile=initial,
            filetypes=[("CSV 파일", "*.csv")],
        )
        if not filename:
            return
        self.recording_path = Path(filename)
        self.recording_full_path = self.recording_path.with_name(self.recording_path.stem + "_full_spectra.csv")
        self.recording_metadata_path = self.recording_path.with_name(self.recording_path.stem + "_metadata.json")
        self.recording_baseline_path = self.recording_path.with_name(self.recording_path.stem + "_baseline.csv")
        self.recording_rows = []
        self.recording_sum_linear = None
        self.recording_count = 0
        self.last_recorded_monotonic = 0.0
        self.recording_full_handle = self.recording_full_path.open("w", newline="", encoding="utf-8-sig")
        self.recording_full_writer = csv.writer(self.recording_full_handle)
        self.recording_full_writer.writerow(
            ["timestamp_local"] + [f"{value:.3f}" for value in self.latest_frame.frequencies_hz]
        )
        self.recording_metadata = {
            "program": "TTRT live spectrum",
            "format_version": 2,
            "started_local": datetime.now().isoformat(timespec="seconds"),
            "target": self.target_var.get(),
            "phase_at_start": self.phase_var.get(),
            "azimuth_deg": self.azimuth_var.get() or None,
            "elevation_deg": self.elevation_var.get() or None,
            "center_frequency_hz": settings.center_hz,
            "sample_rate_hz": settings.sample_rate_hz,
            "sdr_gain_db": float(self.gain_var.get()),
            "frequency_correction_ppm": settings.ppm,
            "integration_seconds": settings.integration_seconds,
            "hydrogen_rest_frequency_hz": HYDROGEN_LINE_HZ,
            "velocity_definition": "radio, uncorrected for Earth motion and LSR",
            "baseline_applied": self.baseline is not None,
            "full_spectra_values": "uncalibrated averaged power in dB; baseline is stored separately",
        }
        if self.baseline is not None:
            with self.recording_baseline_path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(["frequency_hz", "baseline_power_db"])
                writer.writerows(zip(self.latest_frame.frequencies_hz, self.baseline))
            self.recording_metadata["baseline_file"] = self.recording_baseline_path.name
        self.recording_metadata_path.write_text(
            json.dumps(self.recording_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.recording = True
        self.record_button.configure(text="관측 기록 종료")

    def record_frame(
        self, frame: SpectrumFrame, peak_index: int, candidate_snr: float, rfi_count: int
    ) -> None:
        if not self.recording:
            return
        now = time.monotonic()
        if now - self.last_recorded_monotonic < 1.0:
            return
        self.last_recorded_monotonic = now
        displayed = frame.power_db.copy()
        if self.baseline is not None and self.baseline.shape == displayed.shape:
            displayed -= self.baseline
        linear = 10.0 ** (displayed / 10.0)
        if self.recording_sum_linear is None:
            self.recording_sum_linear = linear.copy()
        else:
            self.recording_sum_linear += linear
        self.recording_count += 1
        stamp = frame.timestamp.isoformat(timespec="seconds")
        if self.recording_full_writer is not None:
            self.recording_full_writer.writerow([stamp] + [f"{value:.6f}" for value in frame.power_db])
            self.recording_full_handle.flush()
        frequency_hz = float(frame.frequencies_hz[peak_index])
        self.recording_rows.append([
            stamp,
            self.target_var.get(),
            self.phase_var.get(),
            self.azimuth_var.get(),
            self.elevation_var.get(),
            frame.total_power_db,
            frequency_hz,
            radio_velocity_kms(frequency_hz),
            candidate_snr,
            frame.clip_fraction,
            frame.sample_shortfall,
            rfi_count,
        ])

    def finish_recording(self) -> None:
        from tkinter import messagebox

        if not self.recording:
            return
        self.recording = False
        self.record_button.configure(text="관측 기록 시작")
        if self.recording_full_handle is not None:
            self.recording_full_handle.close()
            self.recording_full_handle = None
            self.recording_full_writer = None
        path = self.recording_path
        if path is None or self.recording_count == 0 or self.latest_frame is None:
            self.recording_path = None
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "timestamp_local", "target", "phase", "azimuth_deg", "elevation_deg",
                "total_power_db", "candidate_frequency_hz", "candidate_radio_velocity_km_s",
                "candidate_indicator", "clip_fraction", "sample_shortfall", "rfi_candidate_channels",
            ])
            writer.writerows(self.recording_rows)

        average_path = path.with_name(path.stem + "_average_spectrum.csv")
        average_linear = self.recording_sum_linear / self.recording_count
        average_db = 10.0 * np.log10(average_linear + 1e-20)
        with average_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frequency_hz", "average_power_db"])
            writer.writerows(zip(self.latest_frame.frequencies_hz, average_db))

        if self.recording_metadata_path is not None:
            self.recording_metadata["ended_local"] = datetime.now().isoformat(timespec="seconds")
            self.recording_metadata["recorded_spectra"] = self.recording_count
            self.recording_metadata["full_spectra_file"] = (
                self.recording_full_path.name if self.recording_full_path else None
            )
            self.recording_metadata_path.write_text(
                json.dumps(self.recording_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        self.recording_path = None
        messagebox.showinfo(
            "관측 기록 저장 완료",
            f"시간 기록:\n{path}\n\n평균 스펙트럼:\n{average_path}\n\n"
            f"전체 스펙트럼:\n{self.recording_full_path}\n\n메타데이터:\n{self.recording_metadata_path}",
        )

    def save_csv(self) -> None:
        from tkinter import filedialog, messagebox

        if self.latest_frame is None:
            messagebox.showinfo("저장할 데이터 없음", "먼저 관측을 시작하세요.")
            return
        initial = f"TTRT_spectrum_{datetime.now():%Y%m%d_%H%M%S}.csv"
        filename = filedialog.asksaveasfilename(
            title="현재 스펙트럼 저장", defaultextension=".csv", initialfile=initial,
            filetypes=[("CSV 파일", "*.csv")]
        )
        if not filename:
            return
        displayed = self.latest_frame.power_db.copy()
        if self.baseline is not None and self.baseline.shape == displayed.shape:
            displayed -= self.baseline
        with Path(filename).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frequency_hz", "power_db", "timestamp_local"])
            stamp = self.latest_frame.timestamp.isoformat(timespec="seconds")
            writer.writerows(zip(self.latest_frame.frequencies_hz, displayed, [stamp] * displayed.size))
        messagebox.showinfo("저장 완료", f"스펙트럼을 저장했습니다.\n{filename}")

    def close(self) -> None:
        self.stop()
        self.root.after(150, self.root.destroy)


def self_test() -> None:
    settings = ReceiverSettings(sample_rate_hz=2_400_000, fft_size=4096, samples_per_read=262_144)
    count = settings.samples_per_read
    tone_offset = 230_000.0
    t = np.arange(count) / settings.sample_rate_hz
    rng = np.random.default_rng(1234)
    samples = 0.2 * np.exp(2j * np.pi * tone_offset * t)
    samples += 0.01 * (rng.normal(size=count) + 1j * rng.normal(size=count))
    frame = calculate_spectrum(samples.astype(np.complex64), settings, smooth_bins=1)
    peak_hz = frame.frequencies_hz[np.argmax(frame.power_db)]
    error_hz = abs(peak_hz - (settings.center_hz + tone_offset))
    bin_width = settings.sample_rate_hz / settings.fft_size
    if error_hz > bin_width * 1.5:
        raise AssertionError(f"피크 검출 오차가 큽니다: {error_hz:.1f} Hz")

    frequencies = np.linspace(HYDROGEN_LINE_HZ - 1_000_000, HYDROGEN_LINE_HZ + 1_000_000, 4096)
    mock_power = -50.0 + 4.0 * np.exp(-0.5 * ((frequencies - (HYDROGEN_LINE_HZ - 120_000)) / 90_000) ** 2)
    candidate, indicator = broad_line_candidate(frequencies, mock_power)
    candidate_error = abs(frequencies[candidate] - (HYDROGEN_LINE_HZ - 120_000))
    if candidate_error > 15_000 or indicator < 3:
        raise AssertionError("넓은 수소선 후보 검출 시험에 실패했습니다.")
    velocity = radio_velocity_kms(HYDROGEN_LINE_HZ - 120_000)
    if not 24.0 < velocity < 26.5:
        raise AssertionError("도플러 속도 변환 시험에 실패했습니다.")
    rfi_test = np.full(4096, -50.0)
    rfi_test[2300] = -35.0
    if not detect_narrow_rfi(rfi_test)[2300]:
        raise AssertionError("좁은 RFI 후보 검출 시험에 실패했습니다.")
    clip_settings = ReceiverSettings(fft_size=4096, samples_per_read=8192)
    clipped = np.full(8192, 1.0 + 1.0j, dtype=np.complex64)
    clip_frame = calculate_spectrum(clipped, clip_settings, remove_dc=False, smooth_bins=1)
    if clip_frame.clip_fraction < 0.99 or clip_frame.sample_shortfall != 0:
        raise AssertionError("입력 clipping 또는 샘플 수 검사에 실패했습니다.")
    print(
        f"SELF-TEST OK: tone error={error_hz:.1f} Hz, bin={bin_width:.1f} Hz, "
        f"broad-line error={candidate_error:.1f} Hz, velocity={velocity:.2f} km/s, "
        "RFI/clipping checks=OK"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="TTRT 실시간 중성수소선 스펙트럼 표시기")
    parser.add_argument("--self-test", action="store_true", help="GUI 없이 신호 처리 자체 시험")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    import tkinter as tk

    root = tk.Tk()
    SpectrumApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
