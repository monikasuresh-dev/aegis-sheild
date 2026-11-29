# Aegis Shield browser extension

Checks one participant's video on a web call (Meet, Teams, Zoom web, or any page with a `<video>`) for face-swap and voice-clone cues.
Analysis runs on your own computer: the extension only captures frames and sound from the video you pick and sends them to the local server.

1. Start the server: `python -m aegis.server`
2. Chrome: `chrome://extensions` → Developer mode → Load unpacked → choose this `extension` folder.
3. On the call page, click the Aegis icon → **Pick a video on this page**, then click the participant's video.

It uses `activeTab`, so it only touches a page after you click the icon, and it holds no broad site access.
Limits: it reads the top page and same-origin frames; sites that serve video cross-origin without CORS cannot be read; the call's own audio is never altered.
