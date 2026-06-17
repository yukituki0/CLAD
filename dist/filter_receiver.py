import os
import cv2
import numpy as np
import tkinter as tk
import socket
import ctypes

COOL_FILE="cube\cool.cube"
WARM_FILE="cube\warm.cube"
DARK_FILE="cube\dark.cube"


class WindowsScreenFilter:
    def __init__(self):
        self.root = tk.Tk()

        # 1. Get entire screen resolution
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()

        # 2. Transparent overlay window configurations
        self.root.geometry(f"{screen_width}x{screen_height}+0+0")
        self.root.overrideredirect(True)
        self.root.wm_attributes("-topmost", True)  # Always keep on top
        self.root.wm_attributes("-alpha", 0.0)     # Initially fully transparent

        # 3. Canvas setup for color masking
        self.canvas = tk.Canvas(self.root, width=screen_width, height=screen_height, highlightthickness=0)
        self.canvas.pack()
        self.rect_id = self.canvas.create_rectangle(0, 0, screen_width, screen_height, fill="", outline="")

        # 4. Critical Windows Hack: Apply Click-Through (Mouse Transparent style)
        self.root.update()  # Force window generation to fetch valid HWND handle
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            style = ctypes.windll.user32.GetWindowLongW(hwnd, -20) # GWL_EXSTYLE
            # WS_EX_LAYERED (0x80000) | WS_EX_TRANSPARENT (0x20)
            style |= 0x00080000 | 0x00000020 
            ctypes.windll.user32.SetWindowLongW(hwnd, -20, style)
            print("[System] Windows OS Click-Through style applied successfully.")
        except Exception as e:
            print(f"[OS Warning] Non-Windows OS or Handle error. Skipping click-through: {e}")

        # 5. Load and Dynamically Parse .cube LUT Files
        print("[LUT Engine] Analyzing and extracting profiles from .cube tracks...")
        self.color_warm = self.extract_lut_bias(WARM_FILE, (255, 130, 20))
        self.color_cool = self.extract_lut_bias(COOL_FILE, (30, 90, 255))
        self.color_dark = self.extract_lut_bias(DARK_FILE, (15, 15, 15)) # Deep neutral base
        
        print(f" -> Extracted Warm Base RGB: {self.color_warm}")
        print(f" -> Extracted Cool Base RGB: {self.color_cool}")
        print(f" -> Extracted Dark Base RGB: {self.color_dark}")

    def extract_lut_bias(self, file_path, default_color):
        """
        Parses the 3D .cube asset, calculates overall color casting bias,
        and converts it to a standard 0-255 spectrum to preserve real tone mappings.
        """
        if not os.path.exists(file_path):
            print(f"    [Notice] '{file_path}' missing. Using standard fallback vector: {default_color}")
            return default_color
        try:
            rgb_list = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#') or line.startswith('TITLE') or line.startswith('LUT_3D_SIZE') or line.startswith('DOMAIN'):
                        continue
                    tokens = line.split()
                    if len(tokens) == 3:
                        rgb_list.append([float(tokens[0]), float(tokens[1]), float(tokens[2])])
            if rgb_list:
                avg_rgb = np.mean(rgb_list, axis=0)
                r = int(np.clip(avg_rgb[0] * 255, 0, 255))
                g = int(np.clip(avg_rgb[1] * 255, 0, 255))
                b = int(np.clip(avg_rgb[2] * 255, 0, 255))
                return (r, g, b)
        except Exception as e:
            print(f"    [Error] Critical parse crash on {file_path}: {e}. Fallback triggered.")
        return default_color

    def update_filter_rates(self, warm: float, cool: float, dark: float):
        """
        Blends core LUT pigments according to real-time AI confidences
        and morphs overlay alpha density smoothly.
        """
        total = warm + cool + dark
        if total == 0:
            self.root.wm_attributes("-alpha", 0.0)
            return

        # Normalize probability weights
        w_warm = warm / total
        w_cool = cool / total
        w_dark = dark / total

        # Interpolate mixed RGB matrix derived from real LUT parameters
        r = int((w_warm * self.color_warm[0]) + (w_cool * self.color_cool[0]) + (w_dark * self.color_dark[0]))
        g = int((w_warm * self.color_warm[1]) + (w_cool * self.color_cool[1]) + (w_dark * self.color_dark[1]))
        b = int((w_warm * self.color_warm[2]) + (w_cool * self.color_cool[2]) + (w_dark * self.color_dark[2]))

        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        self.canvas.itemconfig(self.rect_id, fill=hex_color)

        # Handle normalization mapping for 0-100 scale vs 0-1 scale
        alpha_scale = total / 100.0 if total > 1.0 else total
        target_alpha = min(alpha_scale * 0.25, 0.35)  # Cap maximum alpha density at 0.35 to ensure safety
        self.root.wm_attributes("-alpha", target_alpha)

    def run(self, update_callback_func):
        def loop():
            update_callback_func(self)
            self.root.after(30, loop)  # 30ms high-speed polling for ultra-smooth responsiveness (~30 FPS)

        self.root.after(30, loop)
        self.root.mainloop()


#UDP Socket Receiver Cluster Config (Port 5005)
UDP_IP = "127.0.0.1"
UDP_PORT = 5005

print(f"[Network] Binding non-blocking telemetry socket on port {UDP_PORT}...")
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))
sock.setblocking(False)  # Crucial safety: Prevents the Tkinter UI thread from locking up

def network_udp_receiver_logic(filter_instance):
    """
    Background hook that completely flushes the UDP network queue,
    grabs the freshest mood tracking bundle, and triggers immediate blend updates.
    """
    latest_packet = None
    while True:
        try:
            packet, addr = sock.recvfrom(1024)
            latest_packet = packet  # Catch the absolute newest stream data to completely negate lag
        except BlockingIOError:
            break  # Queue completely flushed

    if latest_packet:
        try:
            message = latest_packet.decode().strip()
            # Incoming schema from main.py: "warm_lut,cool_lut,dark_lut"
            parts = message.split(',')
            if len(parts) == 3:
                w = float(parts[0])
                c = float(parts[1])
                d = float(parts[2])
                
                # Push verified floats into the blend array
                filter_instance.update_filter_rates(w, c, d)
        except Exception as e:
            print(f"[Stream Error] Corrupted neural packet dropped: {e}")


if __name__ == "__main__":
    print("Color Mood AI Screen Filter Engine Activated")
    
    # Fire up the engine overlay interface
    filter_app = WindowsScreenFilter()

    # Pass the socket stream decoder routine and run loop
    filter_app.run(network_udp_receiver_logic)