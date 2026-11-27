# Toon Studio

**A small, friendly photo studio for turning everyday pictures into playful art.** Upload an image or use your webcam, try a filter, and download the result. Toon Studio runs locally on your computer, with a lightweight Python server and a responsive browser interface.

## Features

- **Four pages:** Home, About us, Services, and Contact us.
- **Photo upload:** Select an image or drag it into the editor. JPG, PNG, and WEBP are supported; the upload limit is 10 MB.
- **Five image looks:** Toon, Sketch, Pop art, Vintage, and Mono.
- **Live webcam preview:** See a filtered camera feed while you pose.
- **Hand gesture controls:** Show one to five fingers to switch between filters while the camera is running.
- **PNG download:** Save the current preview to your computer.
- **Responsive layout:** Works on desktop and mobile screens.
- **Local processing:** OpenCV processes uploaded images and camera frames on the same computer. The app does not save images to disk.

## Screenshots

Add screenshots here when you are ready to show the project on GitHub. For example:

```md
![Toon Studio home page](docs/home.png)
![Toon Studio photo editor](docs/editor.png)
```

## Requirements

- Python 3.9 or newer
- pip
- A modern browser
- A webcam for the live camera feature

Python's standard library provides the local web server. The external packages used by this project are listed in [`requirements.txt`](requirements.txt): OpenCV and NumPy.

## Install and run

Open a terminal in the project folder (the folder containing `app.py`).

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

If PowerShell does not recognize `py`, use `python` instead:

```powershell
python -m venv .venv
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

When the server starts, open **http://127.0.0.1:8000** in your browser. Stop the server with `Ctrl+C` in the terminal.

## Using the studio

1. Open the **Home** page or choose **Services** in the navigation.
2. Drop an image into the upload area or click it to browse for a photo.
3. Choose a filter from the menu. The preview updates using the local Python image processor.
4. Select **Download PNG** to save the current result.
5. To try the live camera, choose **Start live camera** and allow camera access in your browser. Choose **Stop live camera** when finished.

The webcam feature requires a secure browser context. `http://127.0.0.1:8000` is treated as localhost by modern browsers. If camera access is blocked, check your browser's camera permission for localhost.

Gesture controls load MediaPipe Tasks Vision and its hand-landmarker model from Google's CDN the first time the camera starts, so an internet connection is needed to initialize hand tracking. Landmark detection runs in the browser. Hold one hand in view with your palm facing the camera and keep the chosen finger count steady briefly:

| Raised fingers | Filter |
| ---: | --- |
| 1 | Toon |
| 2 | Sketch |
| 3 | Pop art |
| 4 | Vintage |
| 5 | Mono |

You can still select filters from the menu if gesture tracking does not load or you prefer not to use it.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Starts the local HTTP server, serves the website pages and assets, and handles image-filter requests. |
| `main.py` | Contains OpenCV and NumPy image-processing functions for all five looks. |
| `templates/index.html` | Home page and photo editor. |
| `templates/about.html` | About us page. |
| `templates/services.html` | Filter descriptions and photo editor. |
| `templates/contact.html` | Contact page and email form. |
| `styles.css` | Shared responsive styling. |
| `app.js` | Navigation, image upload, webcam preview, filter selection, and PNG download behavior. |
| `requirements.txt` | External Python packages required by the app. |

## How the filters work

- **Toon:** Fast edge-preserving bilateral smoothing, local detail enhancement, smooth-stepped cel shading, and local-darkness plus Scharr outlines create a vibrant cartoon look while keeping facial features sharp.
- **Sketch:** Gentle bilateral denoising, tonal pencil dodge, and fine contour strokes produce a clean, detailed graphite sketch on white paper.
- **Pop art:** Textures are smoothed at both full and compact region scales for clean bold color blocks, paired with crisp ink lines and a tiled Ben-Day halftone dot screen.
- **Vintage:** A warm sepia tone and softer contrast create a familiar film-photo look.
- **Mono:** A black-and-white conversion with a small contrast lift creates a crisp monochrome result.

The Python processor preserves each image's aspect ratio and limits very large inputs to keep previews responsive.

## Privacy and contact form

The web server binds to `127.0.0.1`, so it is available only on your own computer by default. Images are sent from the browser to this local server for filtering, kept in memory for the request, and not written to disk. Hand landmarks are detected in the browser; the camera image is not sent to Google's CDN. The browser downloads the tracking code and model from the CDN when gesture control starts. Avoid changing the server binding to a public address unless you intend to expose the app to other devices and have added appropriate safeguards.

The Contact form opens the visitor's email application; it does not send or store the message itself. Before publishing, replace the demo address `hello@toonstudio.example` in `templates/contact.html` and `app.js` with an address you monitor.

## Troubleshooting

- **`ModuleNotFoundError` for `cv2` or `numpy`:** Activate your virtual environment and run `python -m pip install -r requirements.txt`.
- **Port 8000 is already in use:** Change `PORT = 8000` in `app.py` to another available port, then open that port in the browser.
- **Camera permission is unavailable:** Use `http://127.0.0.1:8000`, allow camera access in the browser, and make sure another app is not using the webcam.
- **Gesture controls do not load:** Check the internet connection and reload the page. You can still change filters using the on-screen menu.
- **An image is rejected:** Use a JPG, PNG, or WEBP image smaller than 10 MB.

## License

No license has been selected yet. Add a `LICENSE` file before redistributing the project if you want to specify how others may use it.
