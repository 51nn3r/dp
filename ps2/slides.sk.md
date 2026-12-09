---
marp: true
theme: default
size: 16:9
paginate: true
footer: 'Aleksandr Bukhtoiarov, Univerzita Komenského, FMFI UK, Magisterský program Aplikovaná informatika'
style: |
  img { display: block; margin: 0 auto; }
  .columns { display: grid; grid-template-columns: 1.5fr 1fr; gap: 2rem; align-items: center; }
  table { font-size: 0.72em; margin: 0 auto; }
---

<!-- _paginate: false -->
<!-- _footer: '' -->

# Shapleyho credit-assignment pre algoritmus Dreamer<br>v úlohách s terminálnou odmenou

<br>

**Bc. Aleksandr Bukhtoiarov**
Školiteľ: **Mgr. Marek Šuppa**

Univerzita Komenského v Bratislave — FMFI
Magisterský program Aplikovaná informatika

Projektový seminár 2 · 11.12.2026

<!--
Speaker: Dobrý deň. Na prvom seminári som ukázal myšlienku a prvý pilot. Dnes: aká presne je metóda, dva kontrolované experimenty s viacerými seedmi, čo funguje, čo nie, a plán do finálnej práce.
-->

---

# Pripomenutie: jedna odmena na konci

![w:950](images/slide_03_terminal_reward.png)

- Agent urobí N diskrétnych rozhodnutí; prostredie povie len *správne / nesprávne* na konci
- Otázka práce: ktoré rozhodnutia si zaslúžia kredit?

<!--
Speaker: Nastavenie sa nezmenilo. Epizóda je postupnosť diskrétnych rozhodnutí a jediná spätná väzba je jedno číslo na konci. Každé rozhodnutie dostane ten istý signál, takže gradient je šumný, a tým viac, čím viac je rozhodnutí.
-->

---

# Metóda na jednom slajde

<div class="columns">
<div>

![w:620](images/slide_04_shapley_split.png)

</div>
<div>

- **Hráči**: rozhodnutia (alebo úseky rozhodnutí)
- **Koalícia S**: tieto rozhodnutia nahradené základným (tu: opačná odpoveď)
- **Hodnota v(S)**: **model sveta** agenta predpovie odmenu upravenej trajektórie
- **Kredit**: −φᵢ, Shapleyho hodnota z M náhodných poradí, cena M·(P+1) volaní modelu

</div>
</div>

<!--
Speaker: Rozhodnutia sú hráči kooperatívnej hry. Koalícia je množina rozhodnutí nahradených základným; pri rozhodnutiach áno-nie je základom opačná odpoveď. Hodnota koalície je odmena, ktorú model sveta predpovie pre upravenú trajektóriu. Model sveta sa učí len z vlastných trajektórií a odmien agenta. Shapleyho hodnoty odhadujem vzorkovaním permutácií: M náhodných poradí, každé stojí P plus jedno vyhodnotenie modelu sveta. Kredit rozhodnutia je mínus Shapleyho hodnota jeho nahradenia.
-->

---

# Od PS1

| PS1 (máj) | teraz |
|---|---|
| zmrazený LLM, aritmetika, 1 seed | malé modely, úlohy s presne známou odpoveďou |
| Shapley 0.30 vs 0.13, obe krivky sa zrútili | 5 seedov na hlavné ramená, testy významnosti |
| jeden režim proti druhému | tri režimy z abstraktu + kontroly + ablácie (M, segmentácia) |
| | druhé použitie hry: prijať alebo odmietnuť vlastné úpravy učiaceho sa systému |

<!--
Speaker: Pilot na PS1 bol jeden seed a obe krivky sa neskôr zrútili, preto som sa naň prestal spoliehať. Namiesto toho som postavil dve malé kontrolované úlohy, kde je správna odpoveď presne známa, aby sa dali režimy férovo porovnať a zopakovať s viacerými seedmi.
-->

---

# Úloha 1: rytieri a klamári, len terminálna odmena

- N ľudí, každý povie jedno tvrdenie o jednom alebo dvoch ľuďoch; rytieri hovoria pravdu, klamári klamú
- presne jedno konzistentné priradenie (overené hrubou silou); tréning 2–5 ľudí, test 2–8
- agent: transformer, 203 tis. parametrov, jedno rozhodnutie na osobu
- odmena: **1, ak je celá odpoveď správna, inak 0** — nič za jednotlivé osoby
- model sveta: malý transformer, hádanka + odpoveď → P(správne), učí sa z vlastných odpovedí agenta

<!--
Speaker: Rytieri a klamári: agent musí označiť každého človeka. Prostredie kontroluje len celú odpoveď. Model sveta vidí tie isté hádanky a odpovede agenta s ich odmenami, nič iné.
-->

---

# Tri režimy (ako v abstrakte) a dve kontroly

| kredit rozhodnutia | režim |
|---|---|
| odmena − priemer 4 odpovedí na tú istú hádanku | **len terminálna odmena** (ako GRPO) |
| 1, ak je odpoveď o tejto osobe správna − priemer skupiny | **manuálne tvarovanie** |
| −φ z modelu sveta, hráči = úseky | **Shapley (navrhovaná)** |
| P(správne) z modelu sveta − priemer skupiny, rovnaké pre všetky | kontrola: kritik bez kontrafaktov |
| P(správne) − P(správne s otočeným rozhodnutím) | kontrola: jedna zmena naraz |

Rovnaká politika, prieskum, entropický bonus a aktualizácia pre všetky.

<!--
Speaker: Všetky režimy majú spoločné všetko okrem kreditu. Len terminálna odmena je skupinový základ ako v GRPO. Manuálne tvarovanie dokonca dostane správnosť odpovede o každej osobe. Dve kontroly oddeľujú, čo dáva samotný model sveta, od toho, čo pridáva Shapleyho rozklad.
-->

---

# Výsledok: Shapley s pármi vyhráva v každom seede

![w:1050](images/kk_terminal_credit.png)

Páry **0.85** vs len terminálna odmena **0.53** vs tvarovanie **0.50** (2 ľudia, 5 seedov; Mann–Whitney p = 0.004); páry dosiahnu 0.75 v 5/5 seedoch (medián 13 tis. krokov), ostatné dva režimy v žiadnom

<!--
Speaker: Každý bod je seed, čiarka je priemer. Shapley s pármi rozhodnutí ako hráčmi: 0.85 v priemere a lepšie ako len terminálna odmena vo všetkých piatich seedoch; navyše dosiahne 0.75 v každom seede, kým ostatné dva režimy v žiadnom. Manuálne tvarovanie vôbec nepomáha: lokálne správna odpoveď o jednej osobe môže patriť k nesprávnemu priradeniu. Model sveta ako obyčajný kritik už pomáha, 0.71, ale nestabilne; rozklad pridáva navyše.
-->

---

# Ablácia: segmentácia (kto je hráč)

<div class="columns">
<div>

![w:650](images/kk_segmentation.png)

</div>
<div>

- jednotlivé rozhodnutia = nie lepšie ako len terminálna odmena
- **páry: dobré v každom seede**
- trojice / celá odpoveď: rovnaký priemer, zlyhajú v 1 z 5 seedov
- pri 4–5 ľuďoch sú všetky režimy nízko (0.13–0.22)

</div>
</div>

<!--
Speaker: Segmentácia rozhoduje, či kredit funguje. Jednotlivé rozhodnutia ako hráči nedajú nič navyše oproti len terminálnej odmene, hoci znamienko ich kreditu je správne približne tak často ako pri pároch, takže dôvod je zatiaľ otvorený; páry fungujú v každom seede; hrubší hráči fungujú v priemere, ale v jednom seede zlyhajú. Úprimne o hranici: pri štyroch-piatich ľuďoch sú všetky režimy nízko, terminálna odmena za celú odpoveď je tam slabý signál.
-->

---

# Ablácia: počet vzorkovaných poradí M (páry)

![w:820](images/kk_orders_M.png)

Každé M porazí len terminálnu odmenu v **každom seede**; M = 16 najlepšie (0.91), nie významne nad M = 8 (p = 0.075); cena rastie lineárne s M

<!--
Speaker: Druhá ablácia z abstraktu: počet vzorkovaných poradí. S pármi ako hráčmi už dve poradia porazia len terminálnu odmenu v každom seede. Šestnásť poradí je najlepších a najstabilnejších, ale pri piatich seedoch rozdiel oproti ôsmim nie je významný. Cena rastie lineárne s M, takže v praxi je rozumné malé M s dobrou segmentáciou.
-->

---

# Úloha 2: prijať alebo odmietnuť vlastné úpravy

![w:850](images/registers_acceptance.png)

Bunkový systém na súčinoch v S3; úpravy prenesené späť z koncovej chyby; krok si úpravu **ponechá, len ak je jej Shapleyho hodnota kladná**: 5/8 vs 0/8 behov (Fisher p = 0.013)

<!--
Speaker: Tá istá hra má aj druhé použitie. Učiaci sa systém navrhuje zmeny svojich skorších krokov; ak sa prijmú všetky, zlyhá každý beh. Ak si krok ponechá úpravu len vtedy, keď je jej Shapleyho hodnota, meraná skutočným prepočtom, kladná, vyrieši úlohu päť z ôsmich behov. Aj tu platí, že viac poradí nie je lepšie: šestnásť funguje horšie ako štyri.
-->

---

# Kde metóda končí

- **Bez signálu nie je čo rozdeliť**: dlhé súčiny len s koncovou značkou — neučí sa nič, ani gradientný zostup
- **Veľké hádanky**: všetky režimy 0.13–0.21 pri 5 ľuďoch
- **Tu viac rozhoduje pravidlo učenia**: ak sa kredit použije ako cieľ namiesto gradientu politiky, aj samotná koncová odmena dosiahne 1.00 pri 2 ľuďoch a kredit nič nemení
- **Nie je náhradou spätného šírenia**: prenášanie úprav späť pri učení s učiteľom = target propagation; s presnými deriváciami totožné so spätným šírením, bez nich horšie (CIFAR-10 0.58 vs 0.83)
- Jej miesto: **kde gradient neexistuje** — terminálne odmeny, nediferencovateľné kroky (zápis znamienkom: 3/3 vs straight-through 0/3)

<!--
Speaker: Štyri hranice. Shapley prerozdeľuje signál, nedokáže ho vytvoriť. Pri väčších hádankách sú všetky režimy slabé. Na tejto úlohe dá iné pravidlo učenia, ktoré používa kredit ako cieľ, viac než lepší kredit: tam aj samotná koncová odmena dosiahne 1.00 pri dvoch ľuďoch. A keď som skúsil tie isté spätne prenášané úpravy namiesto spätného šírenia pri učení s učiteľom, ukázalo sa, že je to target propagation: s presnými deriváciami rovnaké, bez nich horšie. Metóda teda patrí tam, kde gradient neexistuje.
-->

---

# Implementácia

- `code/shapley`: presný, Monte Carlo a hierarchický odhad
- `pilot/`: jeden skript na experiment; Shapley cez všetky poradia dávky v **jednom** volaní modelu sveta
- zdieľaný GPU server, izolovaný spúšťač: obmedzený kľúč, bez siete, bez zápisu na disk, len voľné karty
- každý výsledok ukladá celú konfiguráciu a krivku; grafy sa kreslia zo súborov výsledkov

<!--
Speaker: Odhady sú v balíku, experimenty sú malé skripty. Každú koalíciu každého vybraného poradia vyhodnotí model sveta v jednom dávkovom volaní. Behy išli na zdieľanom serveri s dvoma GPU cez izolovaný spúšťač, ktorý som na to napísal, takže každé číslo sa dá znovu spustiť zo zoznamu úloh.
-->

---

# Plán do finálnej práce

1. Podiel kreditov so správnym znamienkom; viac seedov pre kontroly
2. Vlastný základ (prekreslenie z politiky) a prehratie s tým istým šumom v modeli sveta — φ-hodnoty (Li et al. 2026) bez simulátora
3. Úloha s dynamikou, kde model sveta rozvíja trajektóriu dopredu
4. Volania modulov: experti, ktorí sú programami (SAT solver, kalkulačka) — otázky pre ne sú diskrétne, kredit musí byť kontrafaktový
5. Kapitoly: najprv kompletné Background; Method a Experiments z konceptov

<!--
Speaker: Ďalšie kroky. Najprv to, ako často má kredit správne znamienko, a viac seedov pre kontroly. Potom najbližšia nová práca, kontrafaktový Shapleyho kredit, ktorá potrebuje simulátor schopný prehrať ten istý šum: túto úlohu môže prevziať model sveta, a to je medzera, ktorú chcem zaplniť. Potom úloha s dynamikou a volania modulov, kde agent volá solver a musí sa naučiť, na čo sa pýtať, bez akéhokoľvek gradientu.
-->

---

# Kľúčové články a otázka

- **SCAR** (Cao et al. 2025): Shapley cez tokeny / úseky, hodnota z modelu odmeny
- **Kontrafaktový Shapleyho kredit** (Li, Lee, Bareinboim, RLC 2026): akcie prekreslené z politiky, prehratie s tým istým šumom, nezmenená optimálna politika — potrebuje simulátor
- **DreamerV3** (Hafner et al.): model sveta + učenie v predstavách

**Otázka:** môže naučený model sveta nahradiť simulátor pri φ-hodnotách bez straty záruky nezmenenej optimálnej politiky — akú veľkú chybu modelu záruka znesie?

<!--
Speaker: Toto sú tri práce, na ktorých diplomovka stojí. Moja otázka sa týka druhej: jej záruka platí pri presnom simulátore; s naučeným modelom sveta je kredit skreslený chybou modelu a chcel by som vedieť, akú chybu záruka znesie.
-->

---

# Zhrnutie

- Shapleyho kredit z vlastného modelu sveta agenta porazí len terminálnu odmenu aj manuálne tvarovanie (0.85 vs 0.53 vs 0.50, v každom seede)
- **Segmentácia je hlavný parameter**; počet poradí M ju len dolaďuje (M = 16: 0.91)
- Tá istá hra prijme alebo odmietne vlastné úpravy systému (5/8 vs 0/8)
- Hranice sú známe: bez signálu, veľké hádanky, nie náhrada spätného šírenia

<br>

## Ďakujem

<!--
Speaker: Zhrnutie: navrhovaný kredit funguje na kontrolovanej úlohe a je stabilný naprieč seedmi, keď sú hráčmi páry rozhodnutí; tá istá hra filtruje vlastné úpravy systému; a viem, kde metóda končí. Ďakujem.
-->
