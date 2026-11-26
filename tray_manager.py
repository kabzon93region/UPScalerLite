"""
Upscale WebUI - System Tray Manager (multithreaded)
Main thread: tray icon
Server thread: upscale_webui.py (headless, output -> console + file)
Console: single CMD window, managed via kernel32.GetConsoleWindow()
"""
import os, sys, subprocess, signal, threading, ctypes

root = os.path.dirname(os.path.abspath(__file__))
os.chdir(root)
sys.path.insert(0, root)

PID_FILE = os.path.join(root, ".upscale_server.pid")
LOG_FILE = os.path.join(root, "upscaler.log")
_shutdown = threading.Event()
_console_manager = None  # Set later, used by ctrl handler

# WinAPI
kernel32 = ctypes.windll.kernel32
user32 = ctypes.windll.user32
SW_HIDE = 0
SW_SHOW = 5
SW_RESTORE = 9


# ============================================================
#  CONSOLE CLOSE HANDLER (hide instead of close)
# ============================================================
@ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
def _console_ctrl_handler(ctrl_type):
    """Intercept console close (Ctrl+C, close button, etc.) and hide instead."""
    if ctrl_type in (2, 0):  # CTRL_CLOSE_EVENT, CTRL_C_EVENT
        if _console_manager:
            _console_manager.hide()
        return 1  # TRUE = handled
    return 0  # Let default handle it

# Register the handler
kernel32.SetConsoleCtrlHandler(_console_ctrl_handler, 1)


# ============================================================
#  PIPE READER: subprocess PIPE -> console + log file
# ============================================================
def _pipe_reader(pipe, log_file):
    """Read subprocess output line by line, write to both console and log."""
    try:
        for line in iter(pipe.readline, b""):
            text = line.decode("utf-8", errors="replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            log_file.write(text)
            log_file.flush()
    except (ValueError, OSError):
        pass
    finally:
        pipe.close()


# ============================================================
#  SERVER THREAD
# ============================================================
class ServerThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True, name="server")
        self.proc = None
        self.pid = None
        self.ready = threading.Event()
        self._log = None
        self._readers = []

    def run(self):
        # Kill any process using port 7866 before starting
        try:
            r = subprocess.run(
                ["netstat", "-ano"],
                capture_output=True, text=True, timeout=5,
            )
            for line in r.stdout.splitlines():
                if ":7866" in line and "LISTENING" in line:
                    parts = line.split()
                    pid = parts[-1]
                    print(f"  [server] killing stale process PID {pid} on port 7866")
                    subprocess.run(
                        ["taskkill", "/PID", pid, "/F"],
                        capture_output=True, timeout=5,
                    )
        except Exception:
            pass

        cmd = [
            sys.executable,
            "-u",
            "upscale_webui.py",
            "--listen", "0.0.0.0",
            "--port", "7866",
        ]

        try:
            self._log = open(LOG_FILE, "a", encoding="utf-8")
            self.proc = subprocess.Popen(
                cmd,
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self.pid = self.proc.pid
            with open(PID_FILE, "w") as f:
                f.write(str(self.pid))

            # Reader thread: pipe -> console + log
            t = threading.Thread(
                target=_pipe_reader,
                args=(self.proc.stdout, self._log),
                daemon=True,
            )
            t.start()
            self._readers.append(t)

            self.ready.set()
            print(f"  [server] PID {self.pid} started")
        except Exception as e:
            print(f"  [server] FAILED: {e}")
            self.ready.set()
            return

        # Wait for server to exit
        while not _shutdown.is_set():
            if self.proc.poll() is not None:
                print(f"  [server] exited (code {self.proc.returncode})")
                break
            _shutdown.wait(timeout=1.0)

        # Wait for reader threads to finish
        for t in self._readers:
            t.join(timeout=2)

        if self._log:
            self._log.close()

    def stop(self, timeout=5):
        pid = None
        if self.proc and self.proc.poll() is None:
            pid = self.proc.pid
        elif os.path.exists(PID_FILE):
            try:
                pid = int(open(PID_FILE).read().strip())
            except (OSError, ValueError):
                pass

        if pid:
            print(f"  [server] killing PID {pid}")
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    capture_output=True, timeout=5,
                )
            except Exception:
                pass

        if os.path.exists(PID_FILE):
            os.remove(PID_FILE)


# ============================================================
#  CONSOLE MANAGER (this process's own console window)
# ============================================================
class ConsoleManager:
    def __init__(self):
        self._visible = True
        self._lock = threading.Lock()

    def _hwnd(self):
        return kernel32.GetConsoleWindow()

    @property
    def visible(self):
        with self._lock:
            return self._visible

    def show(self):
        with self._lock:
            hwnd = self._hwnd()
            if hwnd:
                user32.ShowWindow(hwnd, SW_RESTORE)
                user32.SetForegroundWindow(hwnd)
            self._visible = True
            print("  [console] shown")

    def hide(self):
        with self._lock:
            hwnd = self._hwnd()
            if hwnd:
                # Try multiple methods to hide the console
                # Method 1: SW_HIDE
                user32.ShowWindow(hwnd, SW_HIDE)
                
                # Method 2: Move off-screen + hide (for Windows 11)
                SWP_HIDEWINDOW = 0x0080
                SWP_NOMOVE = 0x0002
                SWP_NOSIZE = 0x0001
                SWP_NOACTIVATE = 0x0010
                user32.SetWindowPos(hwnd, 0, -32000, -32000, 0, 0,
                    SWP_HIDEWINDOW | SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
                
                # Method 3: If still visible, use FreeConsole to close it
                if user32.IsWindowVisible(hwnd):
                    try:
                        kernel32.FreeConsole()
                    except Exception:
                        pass
            else:
                # No console window found — try FreeConsole anyway
                try:
                    kernel32.FreeConsole()
                except Exception:
                    pass
            self._visible = False

    def toggle(self):
        if self.visible:
            self.hide()
        else:
            self.show()


# ============================================================
#  TRAY ICON (main thread)
# ============================================================
def _create_icon_image():
    from PIL import Image, ImageDraw
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([2, 2, 62, 62], radius=12, fill=(99, 102, 241))
    try:
        draw.text((18, 10), "U", fill="white")
    except Exception:
        draw.ellipse([24, 24, 40, 40], fill="white")
    return img


def run():
    import pystray
    import webbrowser

    global _console_manager
    server = ServerThread()
    console = ConsoleManager()
    _console_manager = console

    server.start()
    server.ready.wait(timeout=10)

    def on_toggle(icon): console.toggle()
    def on_open_browser(icon):
        webbrowser.open("http://127.0.0.1:7866")
    def on_stop(icon):
        _shutdown.set()
        server.stop()
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Open in Browser", on_open_browser),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Toggle Console (Double-click)", on_toggle, default=True),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Stop Service",   on_stop),
    )

    icon = pystray.Icon(
        "Upscale WebUI",
        _create_icon_image(),
        "Upscale WebUI (port 7866)",
        menu,
    )

    def _signal_handler(sig, frame):
        _shutdown.set()
        server.stop()
        icon.stop()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    print("=== Upscale WebUI Tray ===")
    print("Server: http://127.0.0.1:7866")
    print("Right-click tray icon to manage.\n")

    console.hide()

    # Auto-open browser after server starts
    threading.Timer(2.0, lambda: webbrowser.open("http://127.0.0.1:7866")).start()

    try:
        icon.run()
    finally:
        _shutdown.set()
        server.stop(timeout=5)


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        _shutdown.set()
    except Exception as e:
        print(f"Fatal: {e}")
        import traceback; traceback.print_exc()
        input("Press Enter to exit...")
