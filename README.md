# mcpvp — Minecrafti PvP RL-agent

1v1 mõõgavõitlus (1.9+ combat), täis teemantsoomus + teemantmõõk, ilma enchantideta. Hübriid: reeglid sihivad ja klikivad, PPO-agent otsustab taktika.
Treenitakse kiires vektoriseeritud simulaatoris self-play liigaga ning kasutatakse päris serveris Mineflayeri kaudu.

## Failid
| fail | sisu |
|---|---|
| `env.py` | Simulaator: liikumine, sprint, hüpe, maastik (1–2 ploki takistused, seinad), 3D reach AABB-ni, cooldown, crit, i-frames, knockback/w-tap. Sim-to-real: latentsus, müra, füüsika juhuslikustamine, ainult kliendile nähtav info, 4 kaadri mälu. |
| `hybrid.py` | Reeglikiht: sihib alati vastast, klikib ainult kui reach + sihik + laeng on korras. RL valib liikumise, hüppe, sprindi ja löögistrateegia (oota / löö / ainult crit). |
| `bots.py` | 5 skriptitud stiili: `aggro`, `kiter`, `jumper`, `spammer`, `strafer`. |
| `train.py` | PPO + Elo-liiga: skriptitud botid (ankur `aggro@1.0` = 1000 Elo) + kuni 30 snapshot'i, PFSP-valik. `--mode raw` = puhas RL. |
| `techniques.py` | Mõõdab, milliseid tehnikaid poliitika kasutab (strafe, s-tap, w-tap, hüpe, crit, löögikaugus). |
| `humanlike.py` | Inimlikkuse skoor 0–100 (reaktsioon, sihtimine, klikirütm, täpsus, klahvivahetused). |
| `coach.py` | **Treener:** jälgib sinu mängu boti vastu, ütleb pärast igat raundi nõrkused ja kuidas parandada (chatis + `coach_report.html` koos arenguga). |
| `select_best.py` | Valib checkpoint'ide arhiivist tugevaima. |
| `model/pvp_bot.pt` | Tugevaim robotlik mudel (inimlikkus ~67). |
| `model/pvp_bot_human.pt` | **Inimlik sparringupartner** (ping 30–200 ms, reaktsioon, sujuv hiir). |
| `analyze.py` | Võidumäär ja tehnika (täpsus, crit %, sprindilöögid, laeng, võitluse kestus) iga stiili vastu + HTML-kordus. |
| `play.py` + `bridge/bot.js` | Mineflayeri sild: poliitika mängib päris serveris. |
| `bridge/test_server.js` | Lokaalne flying-squid testserver. |

## Kasutamine
```bash
python -m venv .venv && . .venv/bin/activate && pip install torch numpy
(cd bridge && npm install mineflayer flying-squid)

python play.py model/pvp_bot.pt --host minu.server --port 25565 --name RLBot --target MinuNimi
python analyze.py model/pvp_bot.pt --replay replay.html
python techniques.py model/pvp_bot.pt
python humanlike.py model/pvp_bot.pt
```
Litsentsiga kontol (online-mode server): `--auth microsoft`.

### Treeni ise boti vastu (sparring + treener)
```bash
python play.py model/pvp_bot_human.pt --host minu.server --name RLBot --target MinuNimi --coach
```
* `--level auto` (vaikimisi) — **raskus kohandub sinu järgi**: kui bot võidab, läheb ta kergemaks, kui sina võidad, raskemaks (eesmärk ~50% võite). Tase salvestub (`sparring_level.json`), nii et järgmine kord jätkad samalt tasemelt. Tase 0–100 näitab ka sinu arengut.
* `--level algaja | kerge | keskmine | raske` või number 0..1 — fikseeritud raskus.
* `--coach` — pärast igat raundi (keegi sureb) saad `/tell` sõnumiga tulemuse ja 3 suurimat nõrkust koos nõuandega;
  täisraport on terminalis ja `coach_report.html`-is (kõik raundid + areng graafikutena). Ajalugu: `coach_history.json`.
  `--coach-chat chat` saadab üldchati, `off` ei saada midagi.
* Treener mõõdab: täpsus, klikkide spämm, w-tap, sprindilöögid, crit, strafe, paigal seismine, sihtimise viga,
  löögikaugus (sina vs bot), kes saab vahetuse esimese löögi, kombod, jump reset.
* Iga suurima nõrkuse kohta annab treener **konkreetse harjutuse** ("Mida treenida").
* `python coach.py report` — ehita raport ajaloost uuesti.

## Kuidas lõppmudel treeniti
1. Imitatsioon (2000 sammu) õpetajalt, kes kombineerib juhuslikult strafe, s-tap, w-tap, jump reset ja crit tehnikaid; entroopiaboonusega, et poliitika jääks uudishimulikuks.
2. PPO + Elo-liiga + PFSP, entroopia 0.01 (`python train.py --steps 170e6 --bc-steps 2000`); checkpoint'id arhiveeriti, parim valiti `select_best.py`-ga.
3. Viimistlus parimast: entroopia 0.005 → 0.0005, lr 1.5e-4, 60M sammu
   (`python train.py --resume best.pt --bc-steps 0 --ent-coef 0.005 --ent-final 0.0005 --lr 1.5e-4 --steps 60e6`); jälle parim arhiivist.

## Simulaator vs päris mäng
Mida agent näeb (ainult kliendile kättesaadav info):
- vastase asukoht, kiirus (positsioonide vahest), vaatesuund, maas/õhus, sprint (metadata);
- vastase cooldown — hinnatakse tema viimasest käeviipest (swing-animatsioon);
- vastase hurt — hurt-animatsioonist;
- vastase HP — ainult kui server seda saadab; treeningul peidetud 50% episoodidest;
- maastik 5×5 ruudustikus enda ümber (kõrgus jalgade suhtes).

Ping: igal mängijal juhuslik 30–200 ms. Vastast nähakse (minu ping + tema ping)/2 + 1 tick interpolatsioon (+ värin) hiljem; klikk jõuab serverisse ping/2 hiljem; knockback jõuab kliendini ping/2 hiljem. Agent näeb oma pingi väärtust.
Lisaks: positsiooni/kiiruse müra, knockback ±15%, reach 2.85–3.0.
Mehaanika: täis teemantsoomus, sprindilöögi järel tuleb sprint uuesti vajutada (w-tap), loomulik regen saturation'ist, crit, i-frames, sprint-jump (jump reset).
Nagu päris kliendis: oma liikumine ja vaatamine on kohesed, sihtimist ja reach'i hinnatakse ründaja (hilinenud) vaate järgi, server kontrollib ainult kaugust (+1 ploki tolerantsiga). Oma cooldown loetakse kliki hetkest.

## Treeningu kiirus
PPO uuendus oli pudelikael (~70% ajast). Ühine actor/critic keha + 2 epohhi + 1024 areeni: ~35k → ~68k sammu/s 4 CPU tuumal, sama õppimiskvaliteediga (mõõdetud 6M sammu juures). GPU valitakse automaatselt (`--device auto`: cuda → xpu (Intel Arc, nt MSI Claw) → mps → cpu).

## Teadaolevad piirangud
- Pitch'i sihib alati reegel (ka raw-režiimis); vertikaalset sihtimisviga ei simuleerita.
- Kokkupõrge maastikuga on punktpõhine (mängija laius ignoreeritakse seinte juures); üleulatuvaid plokke pole.
- Soomus on fikseeritud: täis teemant (20 armor, 8 toughness, vanilla valem); enchante, kilpi, toitu, potte, vibusid pole. Muutmiseks: `ARMOR`/`TOUGHNESS` failis `env.py`.
- flying-squid testserver: korralikult töötab ainult `1.18.2`; teiste mängijate info saab ainult varem liitunud klient. Päris Paper-/vanilla-serveris neid piiranguid pole.
- Vastase HP lugemine metadatast sõltub versioonist; kui serveri pluginad seda peidavad, kasutab agent `hp_known=0` režiimi.

## Inimlik mudel (`model/pvp_bot_human.pt`)
Treenitud 150M + 190M sammu (ping 30–200 ms, reaktsioon, sujuv hiir, klahvide min hoidmisaeg ja üks klahvivahetus korraga).
* Inimlikkus **100/100** (reaktsioon ~160 ms, sihtimise viga ~7°, pööramine ~310°/s, täpsus ~65%, klahvivahetusi ~7.7/s).
* Võit inimlike botide vastu: kerge 31%, keskmine 99%, raske 98% (raske inimlikkus 92).
* Stiil: palju hüppeid ja crit'e (~66% löökidest), s-tap ~79% löökidest, strafe ~45% võitlusajast, w-tap harva.
* Live progress: https://robiostrat-crypto.github.io/mcpvp/ (uueneb iga 10 min).
* **Mängi telefonis boti vastu:** https://robiostrat-crypto.github.io/mcpvp/game/ (sama mudel JavaScriptis, treener pärast igat raundi).
