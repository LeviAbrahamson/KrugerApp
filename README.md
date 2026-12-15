# Amberwood Bush Resort guest app (demo)

A demo of the white-label resort guest app from the business plan. Amberwood Bush Resort is fictional, modelled on Skukuza Rest Camp.

- `index.html` is the guest app (home, navigation and Find my room, game drives, dining, My Stay with gate code and Wi-Fi, offers, notifications).
- `owner.html` is the owner dashboard (bookings, payments, offers and slots, feedback, notifications, app content).
- `rooms3d.html` has sample 3D walk-throughs of every room type (bungalows, cottage, guest house, safari tent, campsite) with morning, midday, sunset and night lighting. Open it from "View in 3D" on a room in Offers, or directly, for example `rooms3d.html#tent`. Drag to look, walk with the circle on a phone or W A S D on a computer.
- `rooms3d.html#camp` is the whole camp in 3D: roads, buildings, fences, river and pools from OpenStreetMap (via Overture Maps, ODbL), ground heights from AWS Terrain Tiles, trees placed by land cover. The data is in `data/camp.json`. Map data © OpenStreetMap contributors.
- `vendor/three/` is three.js r187 (MIT), minified, with BufferGeometryUtils, for the 3D rooms.
- `vendor/qrcode.js` is qrcode-generator 1.4.4 (MIT) for the Wi-Fi QR code.

## How data works here

This is a static site with sample data. There is no shared database on GitHub Pages yet:

- The owner dashboard saves changes in the visitor's own browser (localStorage).
- The guest app reads those saved changes when it is opened in the same browser, so an owner can edit content or send a notification and see it in the guest app. Other visitors keep seeing the built-in sample.
- Bookings, payments and chat are simulated.

A real backend (for example Supabase or Firebase) is the next step for sharing data between owner and guests.
