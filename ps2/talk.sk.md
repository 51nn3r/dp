# Text vystúpenia na PS2 (slovensky)

Z poznámok rečníka v `slides.sk.md`; potrebuje kontrolu rodeným hovoriacim.

## 1. Shapleyho credit-assignment pre algoritmus Dreamer v úlohách s terminálnou odmenou

Dobrý deň. Na prvom seminári som ukázal myšlienku a prvý pilot. Dnes: aká presne je metóda, dva kontrolované experimenty s viacerými seedmi, čo funguje, čo nie, a plán do finálnej práce.

## 2. Pripomenutie: jedna odmena na konci

Nastavenie sa nezmenilo. Epizóda je postupnosť diskrétnych rozhodnutí a jediná spätná väzba je jedno číslo na konci. Každé rozhodnutie dostane ten istý signál, takže gradient je šumný, a tým viac, čím viac je rozhodnutí.

## 3. Metóda na jednom slajde

Rozhodnutia sú hráči kooperatívnej hry. Koalícia je množina rozhodnutí nahradených základným; pri rozhodnutiach áno-nie je základom opačná odpoveď. Hodnota koalície je odmena, ktorú model sveta predpovie pre upravenú trajektóriu. Model sveta sa učí len z vlastných trajektórií a odmien agenta. Shapleyho hodnoty odhadujem vzorkovaním permutácií: M náhodných poradí, každé stojí P plus jedno vyhodnotenie modelu sveta. Kredit rozhodnutia je mínus Shapleyho hodnota jeho nahradenia.

## 4. Od PS1

Pilot na PS1 bol jeden seed a obe krivky sa neskôr zrútili, preto som sa naň prestal spoliehať. Namiesto toho som postavil dve malé kontrolované úlohy, kde je správna odpoveď presne známa, aby sa dali režimy férovo porovnať a zopakovať s viacerými seedmi.

## 5. Úloha 1: rytieri a klamári, len terminálna odmena

Rytieri a klamári: agent musí označiť každého človeka. Prostredie kontroluje len celú odpoveď. Model sveta vidí tie isté hádanky a odpovede agenta s ich odmenami, nič iné.

## 6. Tri režimy (ako v abstrakte) a dve kontroly

Všetky režimy majú spoločné všetko okrem kreditu. Len terminálna odmena je skupinový základ ako v GRPO. Manuálne tvarovanie dokonca dostane správnosť odpovede o každej osobe. Dve kontroly oddeľujú, čo dáva samotný model sveta, od toho, čo pridáva Shapleyho rozklad.

## 7. Výsledok: Shapley s pármi vyhráva v každom seede

Každý bod je seed, čiarka je priemer. Shapley s pármi rozhodnutí ako hráčmi: 0.85 v priemere a lepšie ako len terminálna odmena vo všetkých piatich seedoch; navyše dosiahne 0.75 v každom seede, kým ostatné dva režimy v žiadnom. Manuálne tvarovanie vôbec nepomáha: lokálne správna odpoveď o jednej osobe môže patriť k nesprávnemu priradeniu. Model sveta ako obyčajný kritik už pomáha, 0.71, ale nestabilne; rozklad pridáva navyše.

## 8. Ablácia: segmentácia (kto je hráč)

Segmentácia rozhoduje, či kredit funguje. Jednotlivé rozhodnutia ako hráči nedajú nič navyše oproti len terminálnej odmene, hoci znamienko ich kreditu je správne približne tak často ako pri pároch, takže dôvod je zatiaľ otvorený; páry fungujú v každom seede; hrubší hráči fungujú v priemere, ale v jednom seede zlyhajú. Úprimne o hranici: pri štyroch-piatich ľuďoch sú všetky režimy nízko, terminálna odmena za celú odpoveď je tam slabý signál.

## 9. Ablácia: počet vzorkovaných poradí M (páry)

Druhá ablácia z abstraktu: počet vzorkovaných poradí. S pármi ako hráčmi už dve poradia porazia len terminálnu odmenu v každom seede. Šestnásť poradí je najlepších a najstabilnejších, ale pri piatich seedoch rozdiel oproti ôsmim nie je významný. Cena rastie lineárne s M, takže v praxi je rozumné malé M s dobrou segmentáciou.

## 10. Úloha 2: prijať alebo odmietnuť vlastné úpravy

Tá istá hra má aj druhé použitie. Učiaci sa systém navrhuje zmeny svojich skorších krokov; ak sa prijmú všetky, zlyhá každý beh. Ak si krok ponechá úpravu len vtedy, keď je jej Shapleyho hodnota, meraná skutočným prepočtom, kladná, vyrieši úlohu päť z ôsmich behov. Aj tu platí, že viac poradí nie je lepšie: šestnásť funguje horšie ako štyri.

## 11. Kde metóda končí

Štyri hranice. Shapley prerozdeľuje signál, nedokáže ho vytvoriť. Pri väčších hádankách sú všetky režimy slabé. Na tejto úlohe dá iné pravidlo učenia, ktoré používa kredit ako cieľ, viac než lepší kredit: tam aj samotná koncová odmena dosiahne 1.00 pri dvoch ľuďoch. A keď som skúsil tie isté spätne prenášané úpravy namiesto spätného šírenia pri učení s učiteľom, ukázalo sa, že je to target propagation: s presnými deriváciami rovnaké, bez nich horšie. Metóda teda patrí tam, kde gradient neexistuje.

## 12. Implementácia

Odhady sú v balíku, experimenty sú malé skripty. Každú koalíciu každého vybraného poradia vyhodnotí model sveta v jednom dávkovom volaní. Behy išli na zdieľanom serveri s dvoma GPU cez izolovaný spúšťač, ktorý som na to napísal, takže každé číslo sa dá znovu spustiť zo zoznamu úloh.

## 13. Plán do finálnej práce

Ďalšie kroky. Najprv to, ako často má kredit správne znamienko, a viac seedov pre kontroly. Potom najbližšia nová práca, kontrafaktový Shapleyho kredit, ktorá potrebuje simulátor schopný prehrať ten istý šum: túto úlohu môže prevziať model sveta, a to je medzera, ktorú chcem zaplniť. Potom úloha s dynamikou a volania modulov, kde agent volá solver a musí sa naučiť, na čo sa pýtať, bez akéhokoľvek gradientu.

## 14. Kľúčové články a otázka

Toto sú tri práce, na ktorých diplomovka stojí. Moja otázka sa týka druhej: jej záruka platí pri presnom simulátore; s naučeným modelom sveta je kredit skreslený chybou modelu a chcel by som vedieť, akú chybu záruka znesie.

## 15. Zhrnutie

Zhrnutie: navrhovaný kredit funguje na kontrolovanej úlohe a je stabilný naprieč seedmi, keď sú hráčmi páry rozhodnutí; tá istá hra filtruje vlastné úpravy systému; a viem, kde metóda končí. Ďakujem.
