# Aegis Shield browser extension

Checks one participant's video on a web call (Meet, Teams, Zoom web, or any page with a `<video>`) for face-swap and voice-clone cues.
Analysis runs on your own computer: the extension only captures frames and sound from the video you pick and sends them to the local server.

1. Start the server: `python -m aegis.server`
2. Chrome: `chrome://extensions` → Developer mode → Load unpacked → choose this `extension` folder.
3. On the call page, click the Aegis icon → **Pick a video on this page**, then click the participant's video.

It uses `activeTab`, so it only touches a page after you click the icon, and it holds no broad site access.
Limits: it reads the top page and same-origin frames; sites that serve video cross-origin without CORS cannot be read; the call's own audio is never altered.

## Early warning

While the full verdict needs several seconds of clean footage, the badge turns to **Early warning** after about two to three seconds when the face looks much softer than the scene around it (and the neural check does not disagree). It needs a face roughly 110 px wide or larger in the video's own resolution, and it is a hint, never a verdict. The extension sends frames up to 720 px wide.
