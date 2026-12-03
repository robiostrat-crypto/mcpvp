# Üleandmine (viimati uuendatud: pilv, 2026-12-03)

## Seis
- Treening käib PILVES (2 h osad, liiga + exploiter + inimlikud botid ≥50% mitte-self-play mängudest).
- Viimane hindamine: inimlikud botid 97–98%, aimbot aggro 60% 50%, 80% 23%, 100% 15%.
- Live progress: https://robiostrat-crypto.github.io/mcpvp/
- Põhimudel: `model/pvp_bot_human.pt` (inimlikkus 100/100). Pilve-treeningu checkpoint: `backup/training_latest.pt`.

## Pooleli / järgmised sammud
1. Pilves: kui treening platoole jõuab → `select_best.py` → parim mudel `model/` kausta → `export_web.py` → push.
2. Arvutis: boti test päris Minecraftis:
   - `pip install torch numpy`, `cd bridge && npm install`
   - kohalik server (1.18.2, offline-mode) või oma server
   - `python play.py model/pvp_bot_human.pt --host localhost --target SINU_NIMI --coach`
   - pärast mängu vaata coachi raportit (nõrkused + mida treenida).

## Logi (lisa uus rida iga kord)
- 2026-12-03 pilv: treeningu segu parandatud, HANDOFF süsteem loodud.
