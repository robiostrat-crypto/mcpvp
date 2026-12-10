# Üleandmine (viimati uuendatud: arvuti, 2026-12-03 22:30)

## Seis
- Treening käib PILVES (2 h osad, liiga + exploiter + inimlikud botid ≥50% mitte-self-play mängudest).
- Viimane pilve hindamine: inimlikud botid 97–98%, aimbot aggro 60% 50%, 80% 23%, 100% 15%.
- Live progress: https://robiostrat-crypto.github.io/mcpvp/
- Põhimudel: `model/pvp_bot_human.pt`. Pilve-treeningu checkpoint: `backup/training_latest.pt`.
- **Arvutis on bot päris Minecraftis tööle saadud** (1.21.11, päris klient, vt allpool).

## Arvutis tehtud (2026-12-03)
- **Päris-kliendi bot**: `botclient/launch.py` käivitab teise Minecrafti (Fabric + pvpbot mod, kasutaja RLBot),
  `bridge/mod_link.py` räägib modiga (port 5007), `play.py --client mod`. Server: kohalik vanilla 1.21.11
  (`gear.py` / `gear_watch.py` annavad varustuse RCON-iga). Start: `start_bot.bat`, stop: `stop_bot.bat`.
  **Ära ava Minecrafti ise** – kasutaja käivitab boti ise (kasutaja soov).
- Mineflayer 1.21.9+ parandused (`bridge/bot.js`): knockback, player_input, sprint.
- `play.py`: õhku klikke ei raisata (`can_hit`), adaptiivne tase kuni `max`, logi append-režiimis.
- `human.py`: uued tasemed `tipp` (1.5) ja `kiire` (2.0).
- **Simulaatori füüsika vanilla järgi (env.py)**, kontrollitud päris mängu salvestustega (`games.jsonl`):
  - sprindi-knockback järjekord (v/4 + 0.2·dir + 0.5·facing);
  - **hõõrdumine tiku alguse onGround järgi**: hüppe tikil maahõõrdumine. Enne oli sprindihüpe õhus ~0.45 b/t,
    päris MC-s 0.275 → bot õppis kogu aeg hüppama (päris mängus 90% õhus, sai 93% löökidest õhus olles);
  - sisend × 0.98.
- `pipeline.py`: kohalik peenhäälestus + valik (head-to-head vs praegune + inimbottide eval ≥ 0.9).
  - Etapp 1 (tipp): asendas mudeli 18:45 (0.52/0.47, inimbotid 0.997). **NB: tehtud ilma `select_best.py`-ta**,
    fail on arvutis muudetud, aga commitimata; vana koopia `model/old/`.
  - Etapp 3 (kiire + JUMP_COST): kaotas → mudelit ei vahetatud.
  - Etapp 4 (tipp, uus füüsika): käib, valmis ~23:00 (`pipeline4.log`).
- Päris mängu analüüs: kasutaja võitis peaaegu kõik roundid; boti nõrkused: liiga palju hüppamist, tagasi
  liikumine (84%), kasutaja sai 5+ löögi kombosid.

## Pooleli / järgmised sammud
1. Arvutis: vaata `pipeline4.log` tulemust. Kui uus mudel võitis → kontrolli `select_best.py`-ga, siis commit.
2. Pilves: env.py füüsikaparandus mõjutab ka pilve treeningut (vanilla-täpsem) – vana checkpoint õppis vale
   füüsikaga, oota alguses ELO langust.
3. Järgmine: kasutaja-kloon vastane `games.jsonl` põhjal (vaja rohkem andmeid).

## Logi (lisa uus rida iga kord)
- 2026-12-03 pilv: treeningu segu parandatud, HANDOFF süsteem loodud.
- 2026-12-03 arvuti: päris-kliendi bot, vanilla füüsika parandused (knockback, hüppe hõõrdumine), etapid 1–4.
- 2026-12-03 pilv: pullitud arvuti muudatused, pilve treening jätkub UUE füüsikaga (+ combo vastane), algus checkpoints_h3/latest.pt.
- 2026-12-04 pilv: treening uue füüsikaga (2 osa), platoo → select_best: uus `model/pvp_bot_human.pt` (s12032029_upd_04540, margin 0.575 vs vana 0.518; inimbotid 97–100%, combo 98%, aimbot 60% 62%). Vana koopia `model/old/pvp_bot_human_pre_np.pt`. Inimlikkus 98/100. Veebimäng uuendatud. Treening peatatud. **Arvutis: `git pull`, siis testi uut mudelit päris MC-s.**
- 2026-12-04 pilv: STYLE_MATCH treening (inimese vahemikud: hüpe, tagasi, strafe, strafe vahetus, sprindilöök); humanlike.py arvestab 16 mõõdikut; select_best arvestab ka inimlikkust; uus `realcompare.py` (sina vs bot päris mängudest + klassifitseerija test). **Arvutis: mängi botiga paar roundi (`--log games.jsonl`), siis `git add -f games.jsonl` ja push** – pilves teen sellest sinu stiili järgi vahemikud.
- 2026-12-04 pilv: uus `model/pvp_bot_human.pt` = s12040951_upd_00430 (select_best võidud + inimlikkus: inimlikkus 90/100 uue 18-mõõdikulise skoori järgi, vana mudel 76; inimbotid 95–99%). Vana: `model/old/pvp_bot_human_pre_style.pt`. Veebimäng uuendatud. **Arvutis: `git pull` ja testi päris MC-s.**
- 2026-12-04 pilv: uus `model/pvp_bot_human.pt` = s12041032_upd_02310 (inimlikkus 97/100 vs agressiivne+strafe, inimbotid 90–98%). Eelmine (89/100) jäi välja. Veebimäng uuendatud. **Arvutis: `git pull`, testi päris MC-s, salvesta `games.jsonl` ja pushi (`git add -f`).**
- 2026-12-04 arvuti: kasutaja testis uut mudelit (97/100 sim): kasutaja võitis 29/29 roundi tasemel tipp. realcompare (parandatud: boti löögi-event tuleb ~2 tikki hiljem): sarnasus 59/100. Kasutaja: maas, w-tap 72%, crit 24%, strafe 60%, tagasi 6%, täpsus 89%, reaktsioon 164 ms. Bot: õhus 80%, crit 47%, sprindilöök 44%, strafe 39%, reaktsioon 287 ms (päris kliendi viivitus!). STYLE vahemikud (train.py + humanlike.py) muudetud kasutaja järgi. Arvutis treeningut EI tehta (kasutaja soov), kohalik treening peatati. **Pilves: pulli, kasuta uusi vahemikke; järgmine: kasutaja-kloon vastane games.jsonl-ist + päris kliendi viivitus simulaatorisse.**
- 2026-12-04 pilv: päris mängude analüüs (games.jsonl): sina lõid botti 628 korda, bot sind 355. Sinu löögid on 71% sprindilöögid (bot lendab kaugele, kb 0.55); boti löögid 3% sprindiga, 81% õhust (kb 0.23) → bot hüppab/crit'ib ja saab kombo. Simulaatoris võitis bot sinu stiili 98% (vastased liiga nõrgad). Lisatud vastane **h_user = sinu kloon** (train.py: maas, w-tap ~75%, strafe ~60%, suunavahetus, harva taganemine; oma Humanizer USER_LEVEL=tipp). Praegune mudel vs kloon: 56% võit / 24% kaotus (raske vastane = õpib). Treening käib edasi selle vastasega. **Arvutis: pärast uut mudelit mängi uuesti paar roundi ja pushi games.jsonl.**
- 2026-12-04 pilv: 2h kloonitreeningut: kloon püsis ~50/27 (ei paranenud) → USER_SHARE=0.3 (kloon ≥30% mitte-self-play mängudest). Mudelit ei vahetatud.
- 2026-12-04 pilv: select_best (kloon kaalub 4x): uus `model/pvp_bot_human.pt` = s12041834 viimane (inimlikkus 99/100, kloon 59/22 vs vana 55/25, inimbotid 88–98%; kombo-vastane 95→73%). Vana: `model/old/pvp_bot_human_pre_clone.pt`. Veebimäng uuendatud. **Arvutis: `git pull`, mängi paar roundi, pushi games.jsonl.**
- 2026-12-05 pilv: uus `model/pvp_bot_human.pt` = s12051635_upd_03970 (select_best skoor 1.392 vs vana 1.331; sinu kloon sim-is 59/24 vs 53/27; inimlikkus 99). Vana: `model/old/pvp_bot_human_pre_sel7.pt`. Veebimäng uuendatud. **Arvutis: `git pull`, mängi mõni round, pushi `games.jsonl`.** Treening jätkub 2h osadena.
- 2026-12-07 pilv: **treening peatatud kasutaja soovil.** Põhimudel endiselt s12051635_upd_03970. Kandidaadid s12070236_upd_03600 / upd_04050 olid ~0.02 paremad (müra piires), suurem võrdlus (select10c.log) pooleli. Jätkamiseks: `/home/user/train_long.sh` (pilves).
- 2026-12-09 pilv: **env.py tagasilöök = vanilla 1.21**: server arvutab paketi ohvri VIIMASE LIIKUMISDELTA (serveri vaade, ping/2 hiljem) põhjal, mitte kliendi praeguse kiiruse järgi; takeKnockback kaks korda (0.4 eemale, sprindil +0.5 vaatesuunas), vertikaal min(0.4, vy/2+s) ainult kui server peab ohvrit maas olevaks; klient ASENDAB kiiruse. games.jsonl kontroll (554 lööki): vertikaalkiiruse viga 0.074 → 0.003; horisontaal: päris sprindilöök ~0.63, tavaline ~0.33, sim nüüd 0.61 / 0.29. Õhutakistus ja hõõrdumine olid juba vanilla (0.91 / 0.546, 0.98). Treeningut ei käivitatud. Järgmine: punkt 2.
- 2026-12-09 pilv: **punkt 2** games.jsonl põhjal: laadimine (since+0.5)/12.5 klapib täpselt (vahe 9/10/11 tikki → 1.14/1.36/1.6 kahju); mööda löök nullib ka serveri laadimise (21 vs 8) – sim juba nii; sprint ei tule pärast sprindilööki tagasi, kui W+sprint all hoida (18/18), W lahtilaskmine taastab – sim sprint_lock juba nii; i-frames: vähim kahjuvahe 10 tikki – sim juba nii. **Muudetud: kriitiline löök** nõuab nüüd fallDistance>0 (`self.fell`: pärast maast lahkumist vähemalt korra allapoole liigutud), mitte vy<0 – boti 85/85 crit'i klapivad, vana tingimus andnuks tipu tikil 28 vale crit'i. Treeningut ei käivitatud. Järgmine: punkt 3.
- 2026-12-09 pilv: **punkt 3** games.jsonl põhjal (~10 000 tikki ilma tagasilöögita): kiirendus maas/õhus, sprint, hüpe 0.42, sprindihüppe +0.2, gravitatsioon/õhutakistus, hõõrdumine klappisid juba täpselt. **Parandatud: diagonaalliikumine** – klient korrutab sisendi 0.98-ga ja SIIS normaliseerib pikkusele ≤1, nii et W+A/D annab 0.0707 telje kohta (sim andis 0.0693, ~2% aeglasem). Nüüd kõigi kategooriate mediaanviga 0. Treeningut ei käivitatud. Järgmine: punkt 4 (Paper server + 2 mineflayer botti) või kohe punkt 5.
- 2026-12-09 pilv: **punkt 4 alustatud**: Mojangi aadressid olid vaikimisi võrgus keelatud → loodud keskkond `mcpvp` (piston-meta/piston-data.mojang.com lubatud). Valmis, aga KÄIVITAMATA: `realserver/setup.sh` (vanilla 1.21.11, offline, flat, RCON), `realserver/duel.js` (2 mineflayer botti, juhuslikud katsed: sprint/walk/crit/i-frames, ohver seisab/kõnnib/hüppab/strafe, logib tikkide kaupa + serveri kb paketid ja HP), `realserver/compare.py` (kb, kahju, crit vs env.py). Liikumist siin ei võrrelda (mineflayeri füüsika pole vanilla). **Järgmine: uues sessioonis `bash realserver/setup.sh`, server käima, `node realserver/duel.js --trials 300`, `python realserver/compare.py realserver/duel.jsonl`.**
- 2026-12-09 pilv: **punkt 4 tehtud**: vanilla 1.21.11 server + 2 mineflayer botti, 300 katset (~400 lööki). **Parandatud env.py tagasilöök**: server EI arvesta ohvri horisontaalset liikumist (kõnnib/jookseb/strafe'ib – ikka täpselt 0.4, sprindil 0.7 ründajast eemale; eelmine kb on järgmiseks löögiks hääbunud) → horisontaalne serverikiirus = 0. Esimeste löökide kb: mediaanviga 0 (enne 0.04). Kahju: täis-HP löögid 96% täpselt (ülejäänud = regeneratsioon samas paketis). Crit: 99.5% kokkulangevus (rünnak läheb serverisse ENNE sama tiku liikumist – env.py juba nii). Lahtine: maas seisva ohvri vertikaal mineflayeriga 0.361, päris kliendiga (games.jsonl) enamasti 0.4 – env jätab 0.4. duel.js: soomus uuendatakse iga 20 katse järel (muidu kulub katki). Treeningut ei käivitatud. Järgmine: punkt 5.
- 2026-12-09 pilv: **punkt 5 tehtud**: main + realserver-check ühendatud, 2 h treening uue füüsikaga (`train_long.sh`, jätkab `model/pvp_bot_human.pt`-st, 123M sammu, ELO 1339→1807, kaust checkpoints_p5). select_best (25 checkpointi + vana mudel): parim p5_170639 skoor 1.442 vs vana 1.347 (uues füüsikas); sinu kloon 85/15 vs 61/19, combo 98% vs 71%, aimbot 60% 31% vs 20%; inimlikkus 89 vs 99. Fail `checkpoints_p5/sel_best.pt` (koopia projekti failides training/p5_sel_best.pt). **Kasutaja kinnitas: uus `model/pvp_bot_human.pt` = p5_170639** (vana: `model/old/pvp_bot_human_pre_p5.pt`), veebimäng uuendatud. **Arvutis: `git pull`, testi päris MC-s, salvesta `games.jsonl` ja pushi.** Pilves: torch PyPI-st (`pip install torch`), CPU ~17k sammu/s.
- 2026-12-10 pilv: 2. treening pilves (checkpoints_p6, 104M sammu, ELO 1491→1835, kloon 88%). Seejärel **treening viidud GitHub Actionsisse** (`.github/workflows/train.yml`, Actions → Treening → Run workflow; tasuta, avalik repo, ~24k sammu/s, max ~5 h): jätkab harust `train-state` (latest.pt), uuendab `live` haru iga 3 min (veebileht), lõpus select_best vs põhimudel → `train-state/sel_best.pt` + Step summary. Mudeli vahetus jääb käsitsi (kasutaja OK). Reaktsiooni analüüs games.jsonl: tavaline reaktsioon 2 tikki nii botil kui kasutajal, aga 41% juhtudest ootab bot >5 tikki (kasutaja 14%), ~8° sihtimisviga + can_hit hoiab kliki tagasi; `play.py` logib nüüd `policy_click`.
- 2026-12-10 pilv: **paremad vastased**: (1) GitHubi treeningus jookseb paralleelselt exploiter (2 h tsüklid, TORCH_THREADS=2 kummalgi). (2) `user_clone.py`: närvivõrk õpib games.jsonl-ist kasutaja klahvid (pöördfüüsika; NB teised mängijad on kliendis interpoleeritud → hüppe vy ~0.14, kiirendus ~1/3). Puhas võrk-kloon oli liiga nõrk (bot võitis 100%), seega `USER_NN`: h_user liigub nagu võrk, sihib/klikib skriptiga (bot vs see 84/15, skriptitud kloon 87/13). Workflow ehitab klooni igal käivitusel games.jsonl-ist uuesti. Järeldus: sim-vastased pole peamine pudelikael, vaid sim-to-real (päris mängus 0/29).

## JÄRGMINE ÜLESANNE (uues vestluses, säästa tokeneid)
Eesmärk: HT1-taseme bot. Treening on peatatud. Põhimudel p5_170639 (punkt 5, uus füüsika).
Samm 1 = täpne füüsika (sim-to-real), väikeste tükkidena:
1. ✅ TEHTUD (2026-12-09): `env.py` vanilla 1.21 tagasilöök, kontrollitud games.jsonl-iga (vt logi).
2. ✅ TEHTUD (2026-12-09): rünnak/kriitiline löök/sprindi reset/i-frames kontrollitud games.jsonl-iga (vt logi).
3. ✅ TEHTUD (2026-12-09): liikumine kontrollitud games.jsonl-iga (vt logi).
4. ✅ TEHTUD (2026-12-09): vanilla 1.21.11 server + mineflayer: kb parandatud (horisontaal ei sõltu ohvri liikumisest), kahju ja crit klapivad (vt logi).
5. ✅ TEHTUD (2026-12-09): treening uue füüsikaga (`bash train_long.sh`), select_best: kandidaat checkpoints_p5/sel_best.pt (vt logi).
Samm 2 hiljem: HT1 mängijate salvestised → käitumise kloonimine → kloonivastane liigasse.
Ära jälgi treeningut iga 2h (kulutab tokeneid).
