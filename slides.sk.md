---
marp: true
theme: default
size: 16:9
paginate: true
footer: 'Aleksandr Bukhtoiarov, Univerzita Komenského, FMFI UK, Magisterský program Aplikovaná informatika'
style: |
  section {
    font-family: 'DejaVu Sans', 'Segoe UI', sans-serif;
    padding: 60px 70px;
    color: #222;
  }
  h1 {
    font-size: 1.5em;
    margin-bottom: 0.5em;
    color: #222;
  }
  h2 {
    font-size: 1.1em;
    color: #4477AA;
    margin-top: 0.3em;
  }
  footer {
    font-size: 0.55em;
    color: #4477AA;
    font-weight: 600;
    left: 0;
    right: 0;
    width: 100%;
    text-align: center;
  }
  section::after {
    font-size: 0.55em;
    color: #888;
  }
  img {
    display: block;
    margin: 0 auto;
  }
  ul, ol {
    font-size: 0.95em;
  }
  strong {
    color: #4477AA;
  }
  .columns {
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 2rem;
    align-items: center;
  }
---

<!-- _paginate: false -->
<!-- _footer: '' -->

# Shapleyho credit-assignment pre algoritmus Dreamer<br>v úlohách s terminálnou odmenou

<br>

**Bc. Aleksandr Bukhtoiarov**

Školiteľ: **Mgr. Marek Šuppa**

Univerzita Komenského v Bratislave — FMFI

Magisterský program Aplikovaná informatika

Projektový seminár 1 · 15.05.2026

---

# Hlavná motivácia

![w:900](thesis/images/slides/slide_02_efficiency.png)

<!--
Speaker: Začnem s niečím, čo priamo nesúvisí s mojou prácou, ale je skôr jej dôsledkom. Cieľ, ku ktorému sa snažia dostať mnohí ľudia pracujúci s LLM, je vyžmýkať kvalitu väčšieho modelu z menšieho. Vo svojej práci to robím cez Shapleyho a Dreamer.
-->

---

# Formulácia: RL s terminálnou odmenou

![w:1000](thesis/images/slides/slide_03_terminal_reward.png)

<!--
Speaker: Teraz to, čo robím. Toto je posilňované učenie vo formulácii s terminálnou odmenou: epizóda je hodnotená jedným skalárom úplne na konci, žiadna priebežná spätná väzba. Štandardný problém — ako rozdeliť tento jeden signál medzi T akcií.
-->

---

# Nástroj 1: Shapleyho dekompozícia

![w:1000](thesis/images/slides/slide_04_shapley_split.png)

<!--
Speaker: Zo SCAR 2025 beriem kooperatívno-hernú formuláciu. Akcie sú hráči, terminálna odmena je hodnota plnej koalície, Shapleyho dekompozícia dáva každému kroku jeho férový podiel. Jedno riedke R sa mení na hustý signál φᵢ pre každú akciu.
-->

---

# Nástroj 2: model sveta ako orákulum $v(S)$

![w:900](thesis/images/slides/slide_05_world_model_oracle.png)

<!--
Speaker: Shapleyho dekompozícia potrebuje ohodnotiť hodnotu koalície v(S). V RLHF túto úlohu zohráva model odmeny natrénovaný na preference-pároch. U mňa je to model sveta z Dreamera: encoder + GRU + reward head, natrénované na rolloutoch v prostredí cez MSE proti pozorovanému R. Na counterfactual-trajektórii sa akcie mimo koalície nahrádzajú baseline-om, prejdeme v latente, reward head dáva v(S).
-->

---

# Agent: bunková pracovná pamäť

![w:1000](thesis/images/slides/slide_06_cells.png)

<!--
Speaker: Nastavenie agenta je neštandardné. Nie jeden rastúci textový kontext, ale K krátkych buniek, každá je prepisovateľná pamäť. Každá akcia — LLM vyberie bunku a zapíše do nej; do jeho vlastného kontextu sa podáva len aktuálny obsah buniek. Prečo práve takto — vrátim sa k tomu na konci.
-->

---

# Architektúra

![h:500](thesis/images/architecture.png)

<!--
Speaker: Zamrznutý LLM beží len pri zbere rolloutov. Encoder beží na každej bunke zvlášť, GRU aktualizuje stav pod akciou, reward head dáva skalár. Actor a critic — self-attention nad K+1 tokenmi stavu, trénované úplne v imaginácii modelu sveta cez REINFORCE.
-->

---

# Prvý experiment

<div class="columns">
<div>

![w:600](thesis/images/curves.png)

</div>
<div>

- Random — 0.116
- Vanilla — 0.133
- **Shapley — 0.300**

</div>
</div>

<!--
Speaker: Úloha je viackroková aritmetika so zátvorkami, LLM zamrznutý. Vanilla sotva poráža náhodnú politiku. Shapley dvíha výsledok 2.3-krát — hustý signál na bunkovej pamäti dáva prírastok.
-->

---

# Späť k LLM: CoT-balast

![w:1000](thesis/images/slides/slide_09_cot_bloat.png)

<!--
Speaker: Späť k motivácii z prvého slide-u. Štandardná cesta ku kvalite je dlhý kontext alebo chain-of-thought; LLM si dáva medzivýpočty späť do vstupu. S každým krokom kontext rastie, ale reálne v ňom pracuje len malá časť — aktuálne premenné a aktívne hypotézy. Zvyšok je balast, a veľký LLM to zvláda vďaka kapacite.
-->

---

# Dlhodobá hypotéza: menší LLM s bunkami

![w:1000](thesis/images/slides/slide_10_small_vs_large.png)

<!--
Speaker: V mojej formulácii kontext LLM-volania zostáva krátky — len aktuálne bunky. To dáva nádej na dlhodobú hypotézu: na úlohách s dlhým reťazcom uvažovania menší LLM s bunkovou pamäťou môže dohnať väčší LLM bez pamäte. Zdôrazňujem — toto je hypotéza a smer, nie dnešný výsledok; prvý experiment overuje len credit assignment, veľkosť LLM je zatiaľ fixná.
-->

---

# Najbližšie kroky

![w:1000](thesis/images/slides/slide_11_near_term.png)

<!--
Speaker: Prvé — dotiahnuť aritmetický experiment do stabilného riešenia. Súčasných 0.30 od Shapleyho je first run, bez entropy-bonusu a lr-scheduler-u; paralelne treba ground-truth-validovať φ priamym prechodom reálneho LLM. Druhé — pripojiť XGBLoRA, metódu dotrénovania LLM z mojej bakalárskej práce, aby hustý Shapleyho signál tlačil nielen na actor-a, ale na samotný LLM. Tretie — paralelne dopísať chýbajúce kapitoly práce.
-->

---

# Ďalej: porovnanie s konkurenčnými metódami

![w:1000](thesis/images/slides/slide_12_competitors.png)

<!--
Speaker: Keď je pipeline stabilný a LLM sa začne dotrénovávať, cieľ je obísť tri najbližšie credit-assignment metódy na porovnateľných úlohách. AgeMem trénuje agenta v šiestich memory-operáciách cez step-level GRPO. MemAct ponúka operátor Prune&Write nad bunkami a trénuje cez DCPO. RUDDER — return decomposition cez LSTM-prediktor návratu. Všetky tri sú credit assignment v epizódach s riedkou odmenou, ale bez kooperatívno-hernej formulácie a bez modelu sveta ako orákula. Dlhodobo za tým stojí hypotéza z prvého slide-u: empiricky overiť, či menší LLM s bunkovou pamäťou môže dohnať väčší bez pamäte.
-->

---

# Záver

<br>

**GitHub:** github.com/51nn3r/dp

**Thesis:** thesis/en/main.pdf · thesis/sk/main.pdf

<br>

## Ďakujem

<!--
Speaker: Ďakujem. Kód, testy, poznámky k kľúčovým článkom v EN a SK, LaTeX zdroj — na linku.
-->