# A0-R1.0 hand calculations

A bracketed node is a vapor reservoir and an asterisk marks a wet equilibrium pore. Unless specified, the synthetic capacities are 1 pL per pore and 0.1 pL per throat. Vapor boundaries cannot nucleate or invade. The study uses a closed liquid outlet, prescribed temperatures or explicitly synthetic equilibrium potentials, and zero imposed vapor generation in these fixtures.

## Rate, sign and volume conversions

The project and oracle both use $M_w=0.01801528$ kg/mol and $\rho_l=997$ kg/m³. One pL is $10^{-15}$ m³. $X_B=\ln(1-x_\mathrm{water})$ decreases as the vapor water fraction increases. Water current on an edge oriented $i\to j$ is $J_{ij}=g_{ij}(X_{B,j}-X_{B,i})$, with $g$ in mol/s and $X_B$ dimensionless. At a wet pore $k$, incoming water is $q_k=\sum_i g_{ik}(X_{B,k}^s-X_{B,i})$. Positive means condensation. The native OpenPNM pore rate is outward for the solved potential and equals incoming water because the transformation reverses the orientation. The printed Eq. (17) has the opposite algebraic sign. The same reversal converts the printed Eq. (16) difference $r_2-r_1$ to the project convention. The native single-throat rate gives magnitude. Directed water flux is reconstructed with canonical endpoint order and signed potentials. [Aghighi and Gostick (2017)](https://doi.org/10.1007/s10800-017-1126-6)

For owner $C$, $q_C=\sum q_k$ and $\dot V_C=M_wq_C/\rho_l$. The shortest eligible deficit or inventory divided by $|\dot V_C|$ sets the shared interval, unless an earlier topology event requires a new solve. Local gross condensation and evaporation need not equal positive and negative net owner totals. For these source-free fixtures, $0-\dot n_\mathrm{out}-\sum_Cq_C=0$. Over an interval with closed liquid boundaries, $\Delta V=-(M_w/\rho_l)\dot n_\mathrm{out}\Delta t$. An interface transfer is counted once.

## V01 · Conduit, free node and geometry

[0]—1* has $g=10^{-9}$ mol/s, $X_0=-0.22$ and $X_1=-0.20$. Then $J_{01}=+2\times10^{-11}$ mol/s. The native wet-node rate is +20 pmol/s and the reservoir rate is −20 pmol/s.

For [0]—1—2*, $g_{01}=1$ and $g_{12}=2$ in $10^{-9}$ mol/s, and $X_2=-0.20$. The free value is $(-0.22+2(-0.20))/3=-0.206666666666667$, so each edge carries +13.3333333333 pmol/s and the middle balance is zero. With $X_1^s=-0.23$ the middle pore stays gas. With equal saturation $X_1^s=-0.20$ the middle pore instead nucleates and Level A raises its potential to −0.20. The edge rates become +20 and 0 pmol/s, with all condensation at pore 1. This explains the discrepancy when the free-node calculation is compared to the equal-saturation control.

For the geometry check, the pore centers are 100 µm apart, pore diameters are 40 and 60 µm, and the throat diameter is 20 µm. In the non-overlapping sphere–cylinder geometry, $L_i=\sqrt{40^2-20^2}/2=17.3205081$ µm, $L_j=\sqrt{60^2-20^2}/2=28.2842712$ µm, and $L_t=54.3952207$ µm. At $T=350.15$ K, $P=110000$ Pa and prescribed $D=2.5\times10^{-5}$ m²/s, $cD=PD/(RT)$. Equation (2) uses $d^2$ for the width factor. The segment conductances $cDd^2/L$ are $8.72576944\times10^{-8}$, $6.94614151\times10^{-9}$ and $1.20226965\times10^{-7}$ mol/s. Adding the three reciprocal conductances gives $g_\mathrm{eff}=6.10714147\times10^{-9}$ mol/s and 122.1428293 pmol/s for $\Delta X=0.02$. OpenPNM supplies the geometric lengths and the transport solve. The project implements the paper's conductance expression. $D$ is a prescribed input to this check.

## V02–V04 and V09 · Condensation, evaporation and rest

[0]—1* starts with 0.50 pL in pore 1 and has the same $g$ as V01. The 1 s controls clip the native interval within the first admissible event. The separate terminal retraction lets the native clock run to depletion.

| $X_0$ | $q_1$ pmol/s | $\Delta m$ kg in 1 s | $\Delta V$ m³ in 1 s | Pore 1 after 1 s, pL |
|---:|---:|---:|---:|---:|
| −0.22 | +20 | +3.603056e−13 | +3.61389769307924e−16 | 0.861389769307924 |
| −0.18 | −20 | −3.603056e−13 | −3.61389769307924e−16 | 0.138610230692076 |
| −0.20 | 0 | 0 | 0 | 0.50 |

In V09, pore 1 retreats through gas-connected edge 0–1, diameter $20\times10^{-6}$ m. With the water-side 60° receding angle, $P_{g,\mathrm{entry}}=4(0.072)\cos60^\circ/(20\times10^{-6})=7200$ Pa. The equivalent invading-gas angle is 120°. Approach A uses this number for ordering. The 0.50 pL inventory is exhausted after $0.50/0.3613897693=1.38354774391517$ s. Pore 1 then has zero storage and no owner. In V04 the shared scheduler returns “no signed event.”

## V05 · Physical saturation and the empty-pore active set

[0]—1 starts with zero liquid and $g=10^{-9}$ mol/s. At 350.15 K and 110000 Pa, Poling water Antoine constants $A=10.11564$, $B=1687.537$ K and $C=-42.98$ K give $p_s=10^{A-B/(T+C)}=41861.9051005294$ Pa. Thus $X_s=\ln(1-p_s/P)=-0.478943912572831$. At RH 0.99, 1 and 1.01, the free-pore values are −0.472819022195366, −0.478943912572831 and −0.485106548538751. The free pore equals the prescribed reservoir potential before activation. Only RH 1.01 among those three activates pore 1. The reservoir is excluded even when it shares the initial RH.

The refreshed site rate is $10^{-9}(-0.478943912572831+0.485106548538751)=+6.16263597$ pmol/s. The project-sign Eq. (16) diagnostic and the separately solved Eq. (17) agree on this one-edge fixture. The prospective ID is 0, with zero inventory at activation. The first 1 pL credit takes about 8.98 s and appears once in the ledger. At RH $1+10^{-12}$, the strict Eq. (16) selector flags the dry site. A separate cold-start complementarity solve leaves it inactive because its potential deficit, about $6.15\times10^{-13}$, is inside the existing $10^{-11}$ numerical tolerance. The separate checks exercise the strict initial selector and the numerical active-set update.

## V06–V07 · Five-pore branch

Edges are [0]—1*, 1—2, 1—3 and 1—4. Pore 1 initially holds 1 pL. The three sealed branch tips equilibrate at $X=-0.20$ and contribute zero vapor exchange. The signed boundary flux is set by $X_0=-0.22$ and $g=10^{-9}$ mol/s on all edges. The sealed branches are diffusion dead ends. No trapped-gas compression is modeled.

| Target | Diameter µm | $-4(0.072)\cos98^\circ/d$, Pa | Throat pL | Target pL |
|---|---:|---:|---:|---:|
| 2 | 20 | 2004.092654 | 0.20 | 0.80 |
| 3 | 10 | 4008.185308 | 0.10 | 0.90 |
| 4 | 5 | 8016.370615 | 0.05 | 0.95 |

The disposable native IP graph omits the excluded reservoir edge and follows the same order. A lower-pressure edge 2–4 (40 µm) in the inaccessible-edge variant has two dry endpoints initially. For equal 20 µm candidates the smaller native throat ID wins. Relabeling distinct priorities preserves the physical winner.

$q_1=+20$ pmol/s gives $u=0.361389769307924$ pL/s. For throat 1–2, $t_t=0.20/u=0.553419097566066$ s. Once full, the supplied target has no active gas edge and the sealed branches still contribute zero. This explains why the refreshed rate is unchanged. The pore stage takes $0.80/u=2.21367639026426$ s, giving $2.76709548783033$ s total.

| Time s | Throat 1–2 pL | Pore 2 pL | Total pL |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 1 |
| 0.5 | 0.180694884654 | 0 | 1.180694884654 |
| 1 | 0.20 | 0.161389769308 | 1.361389769308 |
| 2 | 0.20 | 0.522779538616 | 1.722779538616 |
| 2.76709548783 | 0.20 | 0.80 | 2.00 |

## V08 · Five-pore redistribution line

[0]—1*—2*—3—[4] uses $g=10^{-9}$ mol/s on each nominal edge. Pores 1 and 2 have 1 pL each, share owner 11, and are joined by a full 0.10 pL throat which blocks vapor. Both boundaries hold $X=-0.22$. With $X_1^s=-0.20$, $q_1=+20$ pmol/s. Pore 3 is the admissible target. With $X_2^s=X_3^s=-0.22$, the branch 2–3–4 is initially at equilibrium and $q_2=0$.

For opposing exchange, set $X_2^s=X_3^s=-0.23$. Free pore 3 lies at $(-0.23-0.22)/2=-0.225$, so $q_2=10^{-9}(-0.23+0.225)=-5$ pmol/s. Owner 11 gets +15 pmol/s, or 0.271042326981 pL/s. It credits 0.10 pL to the distant throat 2–3 in 0.368946065044 s, compared with 0.276709548783 s for the single-sided case. Pore stores 1 and 2 remain full. When the throat fills, pore 3 becomes a supplied wet node and $q_3=10^{-9}(-0.23+0.22)=-10$ pmol/s. The new net is +10 pmol/s and the next 1 pL body stage takes 5.53419097566 s. With zero opposing exchange the body stage takes 2.76709548783 s. The ledger locates the storage destination, with no resolved hydraulic flux.

## V10 · Mixed owners and ties

[0]—1* and [0]—2* start at 0.875 pL and 0.40 pL. Choose $X_0=-0.25$, $X_1^s=-0.125$ and $X_2^s=-0.375$. Conductances are $0.25(10^{-15})\rho_l/(0.125M_w)$ and $0.10(10^{-15})\rho_l/(0.125M_w)$. Then $t_\mathrm{grow}=0.125/0.25=0.50$ s and $t_\mathrm{retreat}=0.40/0.10=4$ s. At 0.50 s the changes are +0.125 and −0.050 pL and the net is +0.075 pL. Pore 2 retains 0.350 pL. The prescribed-rate control uses −0.25 pL/s for the recession and has the same first event time. The tie uses 0.50 pL obligations on each side, $g=2^{-26}$ and $|\Delta X|=2^{-3}$, giving equal rate magnitudes of $2^{-29}$ mol/s and simultaneous endpoints.

## V11 · Merge, true bridge and loop

On [0]—1*—2*—[3], pores 1 and 2 hold 1.00 and 0.50 pL and start with separate owners. Throat 1–2 is 90% filled and connected to pore 1 only. With $X_0=X_3=-0.22$ and $X_1^s=X_2^s=-0.20$, each owner receives +20 pmol/s. The throat needs 0.01 pL, so it completes after $0.01/0.3613897693=0.0276709548783$ s as pore 2 also gains 0.01 pL. Owners 11 and 12 then merge into 11. The merge itself contributes zero independent mass.

The inherited bridge has edges 0–2, 0–1, 1–2, 1–4, 0–4 and 0–3. Pore 1 is full, pore 2 holds 0.5 pL and their throat is full. Throat 1–4 holds 0.04 pL and is attached to pore 1 only. Removing the 0.10 pL bridge leaves liquid components {1} and {2} with 1.04 and 0.50 pL. The pore-2 claim follows the second component. The earlier-onset fixture has a separate owner at pore 5 and uses edges 0–5, 5–6 and 0–6 for growth. An interrupted bridge without the alternate liquid path produces ambiguous vapor attribution at pore 2 and is rolled back. Adding 1–3 and 3–2 on the wet side keeps {1,2,3} connected after opening bridge 1–2, separately from {5}.

## V12 · Contact, numerical resolution and forced rewet

For the fixed-boundary endpoint probe, edges are [0]—1*, 1—2 and [0]—2 with conductances 1, 1 and 2 in $10^{-9}$ mol/s. $X_0=-0.25$, $X_1^s=-0.125$ and $X_2^s=-0.375$. With the throat below full, $X_2=(-0.125+2(-0.25))/3=-0.208333333333$. This path adds +83.3333333333 pmol/s to owner 11's direct +125 pmol/s. At exact full, edge 1–2 stops carrying vapor and the supplied target 2 is fixed at −0.375. Its local rate becomes −250 pmol/s and the owner rate becomes −125 pmol/s. The one-ULP difference at full, divided by the positive partial rate, corresponds to roughly $3.27\times10^{-18}$ s, below the example 1 s clock ULP of $2.22\times10^{-16}$ s. The fixed-boundary trial refuses at interface ownership on its refresh. The two rates are from prescribed morphologies, with no observed autonomous cycle.

For ML-11/13 add edge 0–3 and set $X_1^s=-0.375$, $X_2^s=-0.45$, $X_3^s=-0.125$, with nominal conductances $10^{-9}$ mol/s. Pore 1 is full and pore 3 starts at 0.875 pL. Gas entry through the 40 µm throat 0–1 is favored over the 20 µm outlet side. Another mouth at 1–2 holds either a full parcel or $8.81\times10^{-14}$ of its own capacity. Its base 0.10 pL capacity is scaled by 0.1, 1 and 10. The tiny fraction falls below the $10^{-12}$ activity threshold at each scale and retains strictly positive stored volume. The supported loop geometry permits a directional interrupted event and then forced rewet after switching the channel to $X=-0.24$. The separate ML-11 configurations stop when retreat would leave their other parcel attached to an unsupported partially filled source. Its raw volume and all parent IDs persist through rollback.

The suite exports full-precision manual targets, per-edge and per-pore rates, accepted and rejected events and comparison tolerances. [Runner](../tests/a0_r1_0/run.py)
