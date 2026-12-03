# Guide complet du projet Voltwise — pour comprendre et présenter

Ce document explique **tout le projet en détail et en langage simple** : le problème, les notions de
batterie, chaque méthode numérique (l'intuition, la formule, pourquoi on l'utilise, où elle est dans le
code, comment on l'a validée), l'architecture, l'application, les limites, puis **le déroulé minuté de la
présentation de 10 minutes** et **les questions que le professeur peut poser, avec les réponses**.

> Conseil : lisez d'abord les parties 1 à 3 (le « pourquoi »), puis la partie 4 (les méthodes) une méthode
> à la fois. La partie 9 (questions-réponses) est la plus utile la veille de la présentation.

---

## Sommaire

1. [Le projet en 30 secondes](#1-le-projet-en-30-secondes)
2. [Les notions de batterie à connaître](#2-les-notions-de-batterie-à-connaître)
3. [Ce que fait l'application](#3-ce-que-fait-lapplication)
4. [Les méthodes numériques, une par une](#4-les-méthodes-numériques-une-par-une)
   - 4.1 Intégration (trapèzes, Simpson)
   - 4.2 Interpolation (Lagrange, Newton, Tchebychev, PCHIP, spline)
   - 4.3 Recherche de racine (dichotomie, Newton, sécante)
   - 4.4 Moindres carrés par QR
   - 4.5 Équations différentielles (Euler, RK4)
5. [Les modèles physiques](#5-les-modèles-physiques)
6. [Tendance, back-test et incertitude](#6-tendance-back-test-et-incertitude)
7. [Architecture du code](#7-architecture-du-code)
8. [Validation : les preuves](#8-validation--les-preuves)
9. [Questions probables du professeur (avec réponses)](#9-questions-probables-du-professeur-avec-réponses)
10. [Déroulé de la présentation (10 minutes)](#10-déroulé-de-la-présentation-10-minutes)
11. [Démonstration : quoi cliquer](#11-démonstration--quoi-cliquer)
12. [Limites (à dire honnêtement)](#12-limites-à-dire-honnêtement)
13. [Lexique rapide](#13-lexique-rapide)

---

## 1. Le projet en 30 secondes

**Voltwise** est une application qui répond à deux questions sur la batterie d'une voiture électrique :

1. **Dans quel état est-elle aujourd'hui ?** → l'état de santé, le **SoH**, avec une fourchette.
2. **Combien de temps avant qu'elle passe sous 80 % ?** → une fourchette d'années (ou de cycles).

Elle donne aussi des **conseils** au propriétaire (quelles habitudes de recharge font durer la batterie)
et un **verdict** à l'acheteur d'occasion (meilleure / dans la moyenne / inférieure à la moyenne).

**Le point le plus important pour le cours :** toutes les méthodes numériques (intégration, interpolation,
recherche de racine, moindres carrés, Euler, RK4) sont **programmées par nous, de zéro, avec NumPy
seulement**. Elles sont d'abord **testées sur des problèmes dont on connaît la réponse exacte**, puis
appliquées aux batteries. SciPy n'est utilisé **que dans les tests**, comme référence de comparaison.

Chiffres clés : environ **5 400 lignes** de Python, **71 tests automatiques**, interface Streamlit en français.

---

## 2. Les notions de batterie à connaître

| Notion | Explication simple | Exemple |
|---|---|---|
| **Capacité Q** | La quantité de charge que la batterie peut délivrer, en ampères-heures (Ah) pour une cellule, ou en kWh pour une batterie de voiture. | Cellule NASA : 2 Ah neuve. |
| **SoH** (State of Health, état de santé) | Capacité actuelle ÷ capacité neuve. 100 % = comme neuve. | 1,8 Ah / 2,0 Ah = 90 %. |
| **SoC** (State of Charge, état de charge) | Le niveau de remplissage actuel, comme une jauge (0–100 %). Ne pas confondre avec le SoH ! | Batterie chargée à 80 %. |
| **Seuil de 80 %** | Seuil conventionnel souvent utilisé comme « fin de première vie » : l'autonomie a perdu 20 %. | On cherche quand SoH = 80 %. |
| **Cycle** | Une charge complète puis une décharge complète. Deux demi-charges = un cycle. | |
| **Résistance interne R₀** | La batterie résiste au passage du courant. Elle augmente avec l'âge → moins de puissance, recharge rapide plus lente. | |
| **Recharge rapide (DC)** | Bornes d'autoroute. Plus rapide mais chauffe la batterie → elle s'use un peu plus. | |
| **Vieillissement calendaire** | La batterie vieillit même sans rouler, surtout si elle reste longtemps très chargée et au chaud. | |
| **Vieillissement en cyclage** | L'usure due à l'utilisation (charges / décharges). | |
| **Loi d'Arrhenius** | Les réactions chimiques (donc le vieillissement) accélèrent avec la température, de façon exponentielle. | Chaud = vieillit plus vite. |

**Phrase à retenir :** « On estime le SoH aujourd'hui, puis on cherche quand le SoH passera sous 80 %. »

---

## 3. Ce que fait l'application

### 3.1 Trois niveaux de données

| Niveau | Ce que l'utilisateur donne | Comment on calcule le SoH | Confiance affichée |
|---|---|---|---|
| **1 · Simple** | Modèle, année, kilométrage, taille de batterie, habitudes, climat | Courbe de référence ajustée sur des moyennes de flottes publiées (Geotab) | **Indicative** |
| **2 · Diagnostic** | Fichier CSV d'une application OBD ou d'un test professionnel (avec `soh_percent`) | Valeur mesurée par l'outil de diagnostic + tendance de vos relevés | **Bonne** |
| **3 · Données brutes** | Pour chaque cycle : temps, tension, courant, température (données de **cellule**) | **Intégration du courant** → capacité → SoH, puis tendance et racine | **Élevée** |

Au niveau 3, les résultats sont donnés **en cycles**, pas en années : une cellule de laboratoire testée
à 100 % de profondeur de décharge ne se comporte pas comme une batterie de voiture entière, et on n'a pas
de raison justifiée pour convertir.

### 3.2 Ce que l'utilisateur obtient

- **L'anneau de SoH** : la valeur centrale et la fourchette (par exemple « 93 % entre 89 et 97 % »).
- **Le temps avant 80 %** : par exemple « 6,0 à 10,9 ans » (percentiles 10 et 90), avec la médiane et
  l'équivalent en kilomètres.
- **Les scénarios** : « Habitudes actuelles » comparées à « Recharge plus douce », « Moins de recharge
  rapide », « Limite de charge plus basse », etc. Les habitudes sont **classées** selon les années gagnées.
- **Le verdict acheteur** : on compare le SoH estimé au SoH **attendu** pour une voiture du même âge et
  kilométrage.
- **Les détails** : pour chaque chiffre, la méthode, la formule, l'erreur, et l'origine de la donnée.
- **L'export** : rapport HTML (imprimable en PDF) ou Markdown, généré à partir **du même objet** que
  l'écran.

### 3.3 Les quatre étiquettes d'origine (provenance)

Chaque chiffre porte une étiquette :

- **Mesuré** : vient de vos fichiers.
- **Donnée de référence** : moyennes de flottes publiées.
- **Estimation du modèle** : sort de notre simulateur de vieillissement.
- **Synthétique** : données de démonstration générées par le simulateur (jamais présentées comme réelles).

C'est un choix d'**honnêteté scientifique** : on ne mélange jamais une mesure et une estimation sans le dire.

---

## 4. Les méthodes numériques, une par une

Toutes sont dans `src/batterysim/numerics/`. Pour chaque méthode : **intuition → formule → pourquoi →
où dans l'application → validation**.

### 4.1 Intégration numérique — `numerics/integration.py`

**Intuition.** Intégrer = calculer l'aire sous une courbe. On n'a pas la formule de la courbe, seulement
des points mesurés, donc on approxime l'aire avec des morceaux simples.

**Application batterie.** La capacité d'une décharge est la charge totale sortie de la batterie :

$$Q = \frac{1}{3600}\int_{t_0}^{t_1} -I(t)\,dt \quad [\text{Ah}]$$

(le courant de décharge est négatif dans les données, d'où le signe moins ; ÷ 3600 pour passer des
secondes aux heures). On n'intègre que la partie « en charge » (|I| > 50 mA).

**Méthode des trapèzes.** Entre deux points, on remplace la courbe par un segment de droite :

$$\int_a^b y\,dx \approx \sum_{i} \frac{(x_{i+1}-x_i)(y_i+y_{i+1})}{2}$$

- Erreur : $-\frac{(b-a)h^2}{12}y''(\xi)$ → **ordre 2** : si on divise le pas h par 2, l'erreur est divisée par 4.
- **Avantage décisif : marche avec des pas de temps irréguliers** (chaque trapèze a sa propre largeur).
  C'est le cas des vraies mesures.
- Exacte pour les fonctions linéaires.

**Méthode de Simpson 1/3.** On remplace la courbe par des **paraboles** passant par 3 points :

$$\int_a^b y\,dx \approx \frac{h}{3}\big(y_0 + 4y_1 + 2y_2 + 4y_3 + \dots + 4y_{n-1} + y_n\big)$$

- Erreur : $-\frac{(b-a)h^4}{180}y^{(4)}(\xi)$ → **ordre 4** : h ÷ 2 → erreur ÷ 16.
- Exacte pour les polynômes jusqu'au degré 3.
- **Contraintes** : pas **égaux** et nombre d'intervalles **pair**. Sinon, notre code **refuse** avec un
  message clair (pas de résultat faux en silence).

**Stratégie pour les données irrégulières** (`simpson_resampled`) : on rééchantillonne d'abord sur une
grille uniforme avec l'interpolation **PCHIP**, puis on applique Simpson. On l'utilise comme
**vérification** de la méthode des trapèzes.

**Pourquoi les trapèzes et pas Simpson pour la capacité ?** Les mesures réelles sont irrégulières et
bruitées. Avec du bruit, l'erreur est dominée par le bruit, pas par la méthode : une méthode d'ordre élevé
n'apporte rien. Les trapèzes sont simples, robustes, et acceptent n'importe quel pas.

**Validation.** Test : $\int_0^\pi \sin x\,dx = 2$.

| n | Erreur trapèzes | Erreur Simpson |
|---|---|---|
| 8 | 2,6·10⁻² | 2,7·10⁻⁴ |
| 32 | 1,6·10⁻³ | 1,0·10⁻⁶ |
| 128 | 1,0·10⁻⁴ | 4,0·10⁻⁹ |

Ordre observé (pente sur un graphe log-log) : **2,00** pour les trapèzes et **4,02** pour Simpson.
Théorie : 2 et 4. ✔

> **Comment on mesure un « ordre observé » ?** On trace log(erreur) en fonction de log(h). Si
> erreur ≈ C·hᵖ, alors log(erreur) = log C + p·log h : c'est une droite de pente p. On calcule cette
> pente par moindres carrés (`numerics/errors.py`, fonction `observed_order`).

### 4.2 Interpolation — `numerics/interpolation.py`

**Intuition.** Interpoler = trouver une fonction qui passe **exactement** par des points donnés, pour
estimer des valeurs **entre** ces points.

**Méthodes programmées :**

| Méthode | Idée | Usage dans le projet |
|---|---|---|
| **Lagrange** | $P(x)=\sum y_i L_i(x)$ avec $L_i(x)=\prod_{j\ne i}\frac{x-x_j}{x_i-x_j}$ (vaut 1 en $x_i$, 0 ailleurs) | Démonstration |
| **Newton (différences divisées)** | Même polynôme, écrit $P(x)=c_0+c_1(x-x_0)+c_2(x-x_0)(x-x_1)+\dots$ ; facile d'ajouter un point | Démonstration |
| **Nœuds de Tchebychev** | $x_k=\cos\frac{(2k+1)\pi}{2n}$ : plus de points près des bords | Démonstration (corrige Runge) |
| **Linéaire par morceaux** | Segments entre points voisins | Calculs simples |
| **PCHIP** | Polynôme cubique par morceaux qui **préserve la monotonie** : pas de dépassement | **Courbes de batterie, rééchantillonnage, recherche de racine** |
| **Spline cubique naturelle** | Cubiques par morceaux, dérivée seconde continue ; système tridiagonal résolu par l'algorithme de **Thomas** | Comparaison |

**Le phénomène de Runge** (à savoir expliquer !). On interpole $f(x)=\frac{1}{1+25x^2}$ sur [−1, 1]
avec un polynôme global et des nœuds **uniformes**. Plus on ajoute de nœuds, **plus l'erreur explose** près
des bords :

| Nœuds | Uniformes | Tchebychev | PCHIP |
|---|---|---|---|
| 5 | 0,44 | 0,40 | 0,21 |
| 9 | 1,0 | 0,17 | 0,021 |
| 21 | **60** | 0,015 | 0,013 |

**La constante de Lebesgue** Λ mesure de combien une erreur sur les données (le bruit de mesure) peut être
amplifiée par l'interpolation. Pour 21 nœuds uniformes : Λ ≈ **11 000** ; pour Tchebychev : Λ ≈ 2,9.

**Conclusion pratique (phrase clé) :** on n'ajuste **jamais** un polynôme global de haut degré à des
données de batterie bruitées. On utilise **PCHIP par morceaux** pour les courbes, et des **modèles de bas
degré** (moindres carrés) pour les tendances.

**Pourquoi PCHIP ?** Une courbe de décharge (tension en fonction de la charge) est monotone. Une spline
classique peut osciller et créer de faux maximums. PCHIP choisit les pentes aux nœuds pour **ne jamais
dépasser** les données : la forme est respectée.

**Où dans l'application :**
- aligner les courbes de décharge de différents cycles sur une même grille (q/Q de 0 à 1) ;
- rééchantillonner avant Simpson ;
- transformer la courbe projetée de SoH en fonction continue pour la recherche de racine.

**Validation :** Lagrange = Newton à l'erreur d'arrondi près ; PCHIP et spline naturelle identiques à
SciPy à **3·10⁻¹⁶** près ; erreur de l'interpolation linéaire ≤ h²/8 · max|f''| (vérifié).

### 4.3 Recherche de racine — `numerics/roots.py`

**Intuition.** Trouver x tel que g(x) = 0. Ici, la question métier « quand le SoH passe-t-il sous 80 % ? »
devient :

$$g(t) = \text{SoH}(t) - 0{,}80 = 0$$

**Dichotomie (bisection).**
- On part d'un intervalle [a, b] où g change de signe (g(a)·g(b) < 0).
- On coupe en deux, on garde la moitié où le signe change, on recommence.
- **Toujours converge** (si le changement de signe existe), mais **lentement** : l'erreur est divisée par
  2 à chaque itération (convergence linéaire). Il faut environ log₂((b−a)/tol) itérations.

**Newton–Raphson.**

$$x_{k+1} = x_k - \frac{g(x_k)}{g'(x_k)}$$

- Idée : on suit la tangente jusqu'à l'axe des x.
- **Convergence quadratique** près de la racine : le nombre de chiffres justes double à chaque itération.
- **Mais** : il faut la dérivée, un bon point de départ, et ça peut **échouer** (dérivée nulle → division
  par zéro ; divergence). Quand la dérivée n'est pas connue, on l'approxime par différences finies.

**Sécante.**

$$x_{k+1} = x_k - g(x_k)\frac{x_k - x_{k-1}}{g(x_k)-g(x_{k-1})}$$

- Comme Newton, mais la tangente est remplacée par la droite passant par les deux derniers points.
- Pas besoin de dérivée ; ordre ≈ **1,618** (nombre d'or).

**Validation** sur $x^3 - 2x - 5 = 0$ dans [2, 3] (racine ≈ 2,0945514815) :

| Méthode | Itérations | Erreur finale |
|---|---|---|
| Dichotomie | 44 | 4·10⁻¹⁴ |
| Newton | 6 | 4·10⁻¹⁶ |
| Sécante | 7 | 4·10⁻¹⁶ |

**Gestion des échecs (point fort à mentionner).** Les fonctions ne « plantent » jamais : elles renvoient
un objet `RootResult` avec un **statut** : `converged`, `invalid_bracket` (pas de changement de signe),
`zero_derivative`, `diverged`, `max_iter`, `non_finite`. L'interface affiche ce statut en français.
Les trois cas d'échec sont démontrés dans le laboratoire numérique.

**Dans l'application :** les trois méthodes tournent sur la même courbe et **doivent concorder**. Le
tableau des itérations est visible dans **Détails**.

### 4.4 Moindres carrés par QR — `numerics/fitting.py`

**Intuition.** On a beaucoup de points bruités et on cherche la courbe simple (droite, parabole…) qui
passe **au plus près** de tous, au sens de la somme des carrés des écarts.

**Formulation.** On cherche c qui minimise $\|Ac - y\|^2$ (A = matrice des fonctions de base).

**Pourquoi QR et pas les équations normales ?** Les équations normales $A^TAc = A^Ty$ **mettent au carré
le conditionnement** de A, donc perdent de la précision. Avec la factorisation **QR de Householder**
(A = QR, Q orthogonale, R triangulaire), on résout $Rc = Q^Ty$ par remontée : plus stable.

**Modèles de tendance du SoH :** linéaire, quadratique, loi puissance. Le choix se fait par **back-test**
(voir partie 6). Validation : résultats identiques à `numpy.polyfit`.

### 4.5 Équations différentielles — `numerics/ode.py`

**Intuition.** On connaît la **vitesse de variation** d'une grandeur (dy/dt = f(t, y)) et on veut la
grandeur elle-même au cours du temps. On avance pas à pas.

**Euler explicite (ordre 1).**

$$y_{n+1} = y_n + h\,f(t_n, y_n)$$

On suit la pente au début du pas. Simple mais peu précis : erreur globale en O(h).

**Runge–Kutta 4 (RK4, ordre 4).** On calcule 4 pentes dans le pas et on fait une moyenne pondérée :

$$
\begin{aligned}
k_1 &= f(t_n, y_n) \\
k_2 &= f(t_n + h/2,\ y_n + h k_1/2) \\
k_3 &= f(t_n + h/2,\ y_n + h k_2/2) \\
k_4 &= f(t_n + h,\ y_n + h k_3) \\
y_{n+1} &= y_n + \tfrac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)
\end{aligned}
$$

Erreur globale en O(h⁴).

**Stabilité (question classique !).** Sur l'équation test $y' = \lambda y$ (λ < 0, solution qui décroît) :
- Euler est stable seulement si $|1 + h\lambda| \le 1$, c'est-à-dire **h ≤ 2/|λ|**. Au-delà, la solution
  numérique oscille et explose alors que la vraie solution tend vers 0.
- RK4 est stable pour **h ≤ 2,785/|λ|** environ.
- C'est démontré en direct dans le laboratoire (onglet « Euler vs RK4 », curseurs λ et h).

**Pourquoi pas une méthode implicite ?** Nos modèles **ne sont pas raides** : la constante de temps la plus
rapide est ≈ 30 s (circuit RC de la cellule) et on utilise des pas de 1 s ; pour le vieillissement, des pas
de 7 jours sur des années. Les méthodes explicites suffisent.

**Validation :**

| Test | Euler | RK4 |
|---|---|---|
| Ordre observé sur y′ = −y | **1,01** | **4,07** |
| EDO de vieillissement à coefficients constants (solution exacte connue), h = 10 jours, 10 ans | erreur 1,7·10⁻⁴ | erreur **1,4·10⁻¹³** |

---

## 5. Les modèles physiques

### 5.1 Modèle de vieillissement de la batterie — `simulation/aging.py`

On modélise la **perte de capacité** L(t) (SoH = 1 − L), t en jours :

$$\frac{dL}{dt} = \frac{f_T(T(t))\,\big(k_{cal}\,f_{SoC} + k_{cyc}\,f_{rapide}\,f_{DoD}\,\dot N_{FEC}\big)}{1 + L/L_s}$$

| Terme | Signification |
|---|---|
| $f_T$ | Facteur d'Arrhenius : $\exp[-\frac{E_a}{R}(\frac{1}{T}-\frac{1}{T_{ref}})]$, accélère quand il fait chaud |
| $T(t)$ | Température qui **varie avec les saisons** : $\bar T + A\sin(2\pi t/365)$ |
| $k_{cal}\,f_{SoC}$ | Vieillissement calendaire, plus fort si la batterie reste très chargée |
| $k_{cyc}\,f_{rapide}\,f_{DoD}\,\dot N_{FEC}$ | Vieillissement par utilisation : recharge rapide, profondeur de décharge, nombre de cycles équivalents par jour |
| $1 + L/L_s$ | Le vieillissement **ralentit** avec le temps (la couche SEI s'épaissit) |

**Pourquoi un schéma numérique est indispensable :** à cause de T(t) saisonnière, le coefficient dépend du
temps → pas de solution simple à la main. **Pour valider**, on utilise la version à coefficients
constants, qui a une **solution exacte** :

$$L(t) = L_s\left(\sqrt{1 + \frac{2(kt + L_0 + L_0^2/2L_s)}{L_s}} - 1\right)$$

**Calibration :** profil typique (climat tempéré, 20 % de recharge rapide, ~13 000 km/an) → **1,82 %/an**
de perte sur 4 ans, proche de la moyenne de flottes publiée (≈ 1,8 %/an, Geotab 2024).

**Astuce de calcul :** tout l'ensemble d'incertitude (plusieurs centaines de batteries « possibles ») est
intégré **en une seule fois** comme un vecteur d'état → rapide.

### 5.2 Modèle électro-thermique de cellule — `simulation/electrical.py`

Circuit équivalent de **Thévenin à une branche RC** + modèle thermique :

$$\frac{d\,SoC}{dt} = -\frac{i}{3600\,Q}, \qquad \frac{dV_1}{dt} = -\frac{V_1}{R_1C_1} + \frac{i}{C_1}, \qquad m c_p\frac{dT}{dt} = i^2R_0(T) + \frac{V_1^2}{R_1} - hA(T - T_\infty)$$

Tension aux bornes : $V = OCV(SoC) - iR_0(T) - V_1$.

Il sert à générer les **données synthétiques** (cellules « type NASA ») quand on n'a pas les vraies
données. **Vérifications de conservation** : charge (résidu 6,5·10⁻¹⁴) et énergie (résidu 1,3·10⁻⁸).

### 5.3 Courbe de référence (niveau 1) — `data/reference.py`

$$SoH_{attendu} = 100 - 1{,}55\cdot\text{âge}\cdot k_{climat} - 0{,}17\cdot\frac{km}{10\,000}\cdot k_{rapide}$$

avec une fourchette de ± (1,5 + 0,6·âge) points. C'est une courbe lissée qui reproduit des **moyennes
publiées** (Geotab 2020 et 2024) ; elle décrit **une voiture typique, pas la vôtre**.
k_climat : froid 0,9 / tempéré 1,0 / chaud 1,4.

---

## 6. Tendance, back-test et incertitude

C'est ce qui transforme des points mesurés (niveau 3) en une prévision **honnête**. Code :
`analysis/degradation.py` et `analysis/pipeline.py`.

1. **Capacité par cycle** : intégration (trapèzes) de chaque décharge.
2. **SoH par cycle** : capacité ÷ capacité de référence (moyenne des 3 premiers cycles, plus robuste qu'un
   seul cycle bruité).
3. **Nettoyage** : médiane glissante pour enlever les « pics de régénération » (après un repos, une
   cellule NASA récupère temporairement un peu de capacité).
4. **Ajustement** de trois modèles par moindres carrés (QR) : linéaire, quadratique, loi puissance.
5. **Choix du modèle par back-test** : on ajuste sur le **début** des données (30 %, 50 %, 70 %) et on
   mesure l'erreur sur la **fin**. *Pourquoi ?* L'erreur sur les données d'ajustement favorise toujours le
   modèle le plus flexible (qui « colle » au bruit) ; ce qui compte, c'est de **bien prédire**.
   Un modèle dont l'erreur de back-test dépasse 2,5 fois celle du meilleur est exclu (et c'est affiché).
6. **Racine** : passage à 80 % sur la tendance, avec dichotomie, Newton et sécante.
7. **Ensemble d'incertitude** : modèles × fenêtres de données (50 %, 75 %, 100 %) × **bootstrap des
   résidus** (on refabrique des jeux de données plausibles en remélangeant les écarts). Chaque membre donne
   un passage à 80 %. On affiche **P10, P50 (médiane), P90**.

**Exemple réel (cellule synthétique) :** passage réel au cycle **98,7** ; modèle choisi : linéaire ; avec
50 % des données, la prédiction se trompe de **0,6 cycle**. La loi puissance, elle, se trompe de ~20
cycles → elle est écartée. C'est exactement l'intérêt du back-test.

Pour les niveaux 1 et 2, la fourchette vient d'un ensemble de simulations du modèle de vieillissement où
l'on fait varier la santé de départ et les vitesses de vieillissement (± 25 %).

---

## 7. Architecture du code

```
src/batterysim/
  numerics/    méthodes pures (intégration, interpolation, racines, moindres carrés, EDO, erreurs)
  models/      structures de données : Battery, Cycle, MeasurementSeries, UsageProfile, HealthReport…
  data/        lecture NASA (CSV), CSV brut et diagnostic, contrôles d'unités, table de référence
  analysis/    capacité, SoH, alignement des courbes, tendance, racine à 80 %, incertitude, back-test
  simulation/  modèle électro-thermique, EDO de vieillissement, scénarios, données synthétiques
  advisor/     classement des habitudes, verdict acheteur, construction du rapport, export
  ui/          application Streamlit (affichage seulement)
tests/         71 tests : unitaires, convergence, validation, interface
docs/          méthodes numériques, rapport de validation, sources de données, décisions
```

**Trois idées d'architecture à expliquer :**

1. **Séparation** : `numerics` ne connaît rien aux batteries → chaque méthode est testable seule, sur des
   fonctions mathématiques.
2. **Source unique de vérité** : un seul objet `HealthReport` contient tous les résultats. L'écran et les
   rapports exportés le lisent tous les deux → impossible d'avoir deux chiffres différents.
3. **Pas de plantage** : les erreurs de données donnent des messages clairs en français (« Il manque des
   colonnes dans le fichier… ») et les solveurs renvoient des statuts.

**Pourquoi pas de MATLAB ?** Le jeu NASA existe en `.mat`, mais on utilise sa **version CSV** lue avec
pandas : pas de dépendance à MATLAB ni à SciPy dans l'application.

---

## 8. Validation : les preuves

Toutes générées par `python scripts/validate_numerics.py` → `docs/validation-report.md`.

| Ce qu'on vérifie | Résultat | Attendu |
|---|---|---|
| Ordre des trapèzes | 2,00 | 2 |
| Ordre de Simpson | 4,02 | 4 |
| Ordre d'Euler | 1,01 | 1 |
| Ordre de RK4 | 4,07 | 4 |
| PCHIP / spline vs SciPy | écart 3,3·10⁻¹⁶ | arrondi machine |
| RK4 vs solution exacte du vieillissement | 1,4·10⁻¹³ | ≈ 0 |
| Conservation de la charge (modèle de cellule) | 6,5·10⁻¹⁴ | ≈ 0 |
| Conservation de l'énergie | 1,3·10⁻⁸ | ≈ 0 |
| Capacité intégrée vs enregistrée (synthétique) | < 0,05 % | petit |
| Calibration du vieillissement | 1,82 %/an | ≈ 1,8 %/an |

Plus **71 tests automatiques** (`pytest`) qui passent tous, et un contrôle de qualité du code (`ruff`).

---

## 9. Questions probables du professeur (avec réponses)

**Q1. Pourquoi avoir tout reprogrammé au lieu d'utiliser SciPy ?**
C'est l'objectif du cours : comprendre et maîtriser les méthodes. Nous utilisons SciPy uniquement dans les
tests pour **vérifier** que nos résultats sont identiques (écart 3·10⁻¹⁶ pour PCHIP).

**Q2. Pourquoi les trapèzes plutôt que Simpson pour la capacité, alors que Simpson est plus précis ?**
Parce que les mesures ont des **pas irréguliers** (Simpson exige des pas égaux) et du **bruit** (avec du
bruit, l'ordre élevé n'apporte rien : le bruit domine l'erreur). Simpson est utilisé comme vérification
après rééchantillonnage PCHIP.

**Q3. Qu'est-ce que l'ordre d'une méthode et comment l'avez-vous mesuré ?**
L'erreur se comporte comme C·hᵖ ; p est l'ordre. On divise h par 2 plusieurs fois, on trace log(erreur)
en fonction de log(h) et on mesure la pente. Trapèzes 2,00 ; Simpson 4,02 ; Euler 1,01 ; RK4 4,07.

**Q4. Expliquez le phénomène de Runge.**
Avec un polynôme global et des nœuds uniformes, ajouter des points fait **osciller** le polynôme près
des bords et l'erreur **augmente** (60 avec 21 nœuds pour 1/(1+25x²)). Solutions : nœuds de Tchebychev
(regroupés aux bords) ou interpolation **par morceaux** (PCHIP).

**Q5. Qu'est-ce que la constante de Lebesgue ?**
Le facteur maximal par lequel une erreur sur les données (bruit) peut être amplifiée par l'interpolation.
≈ 11 000 pour 21 nœuds uniformes, ≈ 3 pour Tchebychev, 1 pour l'interpolation linéaire par morceaux.

**Q6. Pourquoi PCHIP et pas une spline cubique ?**
PCHIP **préserve la monotonie** : pas de dépassement ni de fausses oscillations. Une courbe de décharge
est monotone, donc PCHIP respecte sa forme. La spline naturelle est plus lisse (dérivée seconde continue)
mais peut dépasser.

**Q7. Pourquoi trois méthodes de racine ?**
Pour comparer leurs propriétés et pour la **robustesse** : la dichotomie est garantie mais lente (44
itérations), Newton est rapide (6) mais peut échouer, la sécante n'a pas besoin de dérivée (7). Dans
l'application, elles doivent donner la même racine ; si l'une échoue, son statut est affiché.

**Q8. Quand Newton échoue-t-il ?**
Si la dérivée est nulle (division par zéro, exemple x²−1 depuis x₀ = 0), ou si le point de départ est trop
loin et les itérés divergent (exemple arctan depuis x₀ = 1,5). Les deux cas sont montrés dans le labo.

**Q9. Pourquoi RK4 et pas Euler ?**
RK4 est d'ordre 4 : pour la même précision, il faut beaucoup moins de pas (sur l'EDO de vieillissement :
erreur 10⁻¹³ contre 10⁻⁴ avec le même pas). Euler est gardé pour la **comparaison** et pour montrer
l'instabilité.

**Q10. Qu'est-ce que la stabilité d'Euler ?**
Sur y′ = λy avec λ < 0, Euler donne $y_{n+1} = (1 + h\lambda)y_n$. Si $|1 + h\lambda| > 1$, la suite
explose alors que la vraie solution tend vers 0. Condition : h ≤ 2/|λ|.

**Q11. Pourquoi pas une méthode implicite ?**
Nos équations ne sont pas raides (constante de temps la plus rapide ≈ 30 s, pas de 1 s), donc les
méthodes explicites sont stables et suffisantes.

**Q12. Pourquoi l'EDO de vieillissement a-t-elle besoin d'un schéma numérique ?**
La température varie avec les saisons (sinusoïde), donc le coefficient dépend du temps : pas de solution
exacte simple. On valide RK4 sur la version à coefficients constants, qui a une solution exacte.

**Q13. Pourquoi QR pour les moindres carrés ?**
Les équations normales AᵀA mettent au carré le conditionnement → perte de précision. QR (Householder)
est numériquement plus stable.

**Q14. Comment choisissez-vous le modèle de tendance ?**
Par **back-test** : ajustement sur le début des données, test sur la fin. On choisit le modèle qui
**prédit** le mieux, pas celui qui colle le mieux (le plus flexible collerait toujours mieux).

**Q15. D'où vient la fourchette (P10–P90) ?**
D'un **ensemble** : plusieurs modèles × plusieurs fenêtres de données × bootstrap des résidus (niveau 3),
ou variations de la santé de départ et des vitesses de vieillissement de ± 25 % (niveaux 1–2). On prend
les percentiles 10, 50 et 90 des passages à 80 %.

**Q16. Vos données sont-elles réelles ?**
L'application lit le jeu de données **NASA PCoE** (cellules 18650, version CSV) s'il est placé dans
`data/nasa/`. Il n'est pas inclus dans le dépôt (taille / licence). Sinon, on utilise des **données
synthétiques** générées par notre modèle électro-thermique, **toujours signalées** comme telles.

**Q17. Pourquoi les résultats en cycles au niveau 3, pas en années ?**
Une cellule de laboratoire est cyclée à 100 % de profondeur à courant constant, ce qui est plus dur que la
conduite réelle. Sans données sur la configuration de la batterie complète, la conversion ne serait pas
justifiée : on préfère ne pas l'inventer.

**Q18. Le modèle de vieillissement est-il fiable ?**
C'est un modèle **semi-empirique**, calibré sur des moyennes publiées (≈ 1,8 %/an). Il donne des
**estimations avec fourchette**, jamais des garanties — c'est écrit dans l'application et dans les
rapports.

**Q19. Comment garantissez-vous que l'écran et le rapport exporté affichent les mêmes chiffres ?**
Un seul objet `HealthReport` est construit ; l'écran et l'export lisent le même objet. Un test vérifie que
le SoH affiché apparaît dans le rapport exporté.

**Q20. Qu'avez-vous testé ?**
71 tests : ordres de convergence, comparaisons à SciPy et NumPy, cas d'échec des solveurs, lecture des
fichiers et messages d'erreur, conservation dans le modèle de cellule, parcours complets dans l'interface
(démo, acheteur, données brutes, kilométrage très élevé).

---

## 10. Déroulé de la présentation (10 minutes)

La présentation est en ligne (13 diapositives) ; chaque diapositive contient des **notes d'orateur** avec
le texte à dire.

| # | Diapositive | Durée | Message clé à dire |
|---|---|---|---|
| 1 | Voltwise (titre) | 0:30 | Application de santé de batterie ; méthodes programmées de zéro et validées. |
| 2 | Le problème | 0:45 | Deux utilisateurs ; SoH = capacité actuelle / neuve ; seuil 80 %. |
| 3 | Ce que fait l'application | 0:45 | Trois niveaux de données → confiance croissante ; toujours une fourchette. |
| 4 | Architecture | 0:45 | Méthodes d'abord, batterie ensuite ; un seul rapport ; 71 tests. |
| 5 | Intégration | 0:50 | Capacité = ∫I dt ; trapèzes (pas irréguliers) ; ordres 2,00 et 4,02. |
| 6 | Interpolation | 0:50 | Runge ; Lebesgue ; donc PCHIP par morceaux. |
| 7 | Recherche de racine | 0:50 | g(t) = SoH − 0,8 ; 44 / 6 / 7 itérations ; statuts d'échec. |
| 8 | Euler et RK4 | 0:50 | EDO de vieillissement saisonnière ; ordres 1,01 et 4,07 ; stabilité. |
| 9 | Incertitude | 0:45 | QR, back-test, ensemble → P10–P90. |
| 10 | Démonstration | 2:00 | Montrer l'application (voir partie 11). |
| 11 | Validation | 0:30 | Les chiffres correspondent à la théorie. |
| 12 | Limites | 0:30 | Niveau 1 = moyenne ; cycles ≠ années ; données synthétiques signalées. |
| 13 | Conclusion | 0:20 | Chaque méthode a un rôle concret. Questions. |

Total ≈ 10 minutes. Si vous êtes plusieurs : une personne pour 1–4, une pour 5–9, une pour 10–13.

**Avant de présenter :** remplacez sur la diapositive 1 les champs `[Noms des membres du groupe]`,
`[Nom du professeur]` et `[Date]`.

---

## 11. Démonstration : quoi cliquer

1. Double-cliquer sur **`Voltwise.bat`** (il choisit tout seul un port libre et affiche l'adresse).
   Lancer l'application **avant** la présentation pour éviter l'attente.
2. **Accueil** → « ✨ Essayer avec une batterie de démonstration ».
3. **Vue d'ensemble** : montrer l'anneau de SoH et sa fourchette, les étiquettes d'origine (référence /
   modèle), le graphique d'évolution avec la zone ombrée (P10–P90) et la ligne des 80 %.
4. Onglet **Durée de vie** : « 6,0 à 10,9 ans », comparaison « Habitudes actuelles » vs « Recharge plus
   douce », habitudes classées.
5. **Détails et rapport** → onglet **Méthodes** : ouvrir « Temps avant 80 % de SoH » pour montrer le
   tableau des itérations (dichotomie / Newton / sécante).
6. Onglet **Laboratoire numérique** :
   - « Interpolation et Runge » : monter le nombre de nœuds → la courbe rouge (uniforme) explose.
   - « Euler vs RK4 » : augmenter le pas h → « ⚠️ Euler instable ».
7. (Si le temps le permet) **Analyser** → **Données brutes** → cellule de démo synthétique → montrer les
   courbes de décharge alignées (PCHIP) et l'histogramme d'incertitude.

---

## 12. Limites (à dire honnêtement)

- Le **niveau 1** ne mesure pas la batterie : il la compare à une **moyenne** de flottes.
- Le modèle de vieillissement est **semi-empirique** (calibré sur des moyennes), ses coefficients climat /
  recharge rapide sont des hypothèses approximatives.
- Les résultats d'une **cellule** de laboratoire ne sont pas convertis en années de batterie complète.
- Le jeu de données **NASA** n'est pas inclus : sans lui, la démo utilise des données **synthétiques**.
- Hors périmètre : gestion de batterie en temps réel (BMS), sécurité, modèles électrochimiques à EDP,
  prix, lecture OBD en direct.

---

## 13. Lexique rapide

| Terme | Définition courte |
|---|---|
| Ah (ampère-heure) | Unité de charge : 1 A pendant 1 heure. |
| Back-test | Tester un modèle sur des données qu'il n'a pas vues (la fin de la série). |
| Bootstrap | Créer de nombreux jeux de données plausibles en tirant au hasard (avec remise) parmi les écarts observés. |
| Conditionnement | Sensibilité d'un calcul aux petites erreurs. Mauvais conditionnement = perte de précision. |
| Convergence | Les itérés s'approchent de la vraie solution. |
| DoD | Profondeur de décharge (Depth of Discharge). |
| EDO | Équation différentielle ordinaire. |
| FEC | Cycle complet équivalent (Full Equivalent Cycle). |
| Householder | Méthode de factorisation QR par réflexions, numériquement stable. |
| OBD | Prise de diagnostic des voitures ; des applications peuvent y lire le SoH. |
| OCV | Tension à vide (Open Circuit Voltage), dépend du SoC. |
| Ordre p | L'erreur se comporte comme hᵖ. |
| P10 / P50 / P90 | 10 % / 50 % / 90 % des résultats de l'ensemble sont en dessous de cette valeur. |
| PCHIP | Interpolation cubique d'Hermite par morceaux qui préserve la monotonie. |
| Raide (EDO) | Échelles de temps très différentes → exige des méthodes implicites. Pas notre cas. |
| SEI | Couche qui se forme sur l'électrode et cause une partie du vieillissement. |
| Synthétique | Données générées par le simulateur, pas mesurées. |
