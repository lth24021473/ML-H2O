from __future__ import annotations

from collections import deque
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:
    _scipy_ndimage = None


DT_SEC = 300.0
AIR_DENSITY = 1.2
AIR_CP = 1006.0
AIR_RHO_CP = AIR_DENSITY * AIR_CP  # 1207.2 J / (m^3 K)

WATER_DENSITY = 1000.0
WATER_CP = 4180.0
WATER_RHO_CP = WATER_DENSITY * WATER_CP  # 4.18e6 J / (m^3 K)

AHU_MAX_FLOW = 20.0
VAV_MAX_FLOW = 2.0
VAV_MIN_DAMPER = 0.10
VAV_MAX_DISCHARGE_K = 308.15
VAV_REHEAT_KV = 0.108  # m^3 / (hour * sqrt(bar))

MIN_STATIC_PRESSURE_PA = 200.0
MAX_STATIC_PRESSURE_PA = 2000.0
MAX_RECIRCULATION = 0.70
COOLING_COP = 3.5
FAN_EFFICIENCY = 0.90
ECON_K_PER_PA = COOLING_COP / (FAN_EFFICIENCY * AIR_RHO_CP)  # ~0.0032215 K/Pa

PUMP_EFFICIENCY = 0.98
PASCALS_PER_BAR = 100000.0

DEF_SUP_AIR_MIN_K = 285.0
DEF_SUP_AIR_MAX_K = 305.0
DEF_WATER_MIN_K = 310.0
DEF_WATER_MAX_K = 350.0
DEF_DP_MIN_BAR = 0.0
DEF_DP_MAX_BAR = 20.0

WEEKDAY_ELEC_CENTS = np.array(
    [16, 16, 16, 16, 16, 16, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 16, 16, 16, 16, 16],
    dtype=np.float64,
)
WEEKEND_ELEC_CENTS = np.full(24, 16.0, dtype=np.float64)
ELEC_CARBON_KG_MWH = np.array(
    [
        88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
        89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
        102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
        93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
    ],
    dtype=np.float64,
)
ELEC_SCALE_PER_AHU = 80000.0
GAS_SCALE_PER_AHU = 205000.0
GAS_EQUIV_CENTS_KWH = 3.0785
GAS_CARBON_KG_MWH = 181.253

# Exact physical boiler constants matching smart_control/simulator/boiler.py
BOILER_HEAT_RATE_K_PER_STEP = 2.5
BOILER_TANK_CAP_J_PER_K = 1.5 * WATER_RHO_CP  # 6.27e6 J/K
BOILER_TANK_UA_W_PER_K = (
    2.0 * math.pi * 2.0 / (math.log(0.56 / 0.50) / 0.067 + 1.0 / (5.6 * 0.56))
)  # ~6.2508 W/K
HYDRAULIC_CAP_COEFF = WATER_RHO_CP * (VAV_REHEAT_KV * math.sqrt(DEF_DP_MAX_BAR) / 3600.0)  # 560.8 W/K

# Occupancy & internal gain physics matching simulator_flexible_floor_plan.py
OCC_SENSIBLE_HEAT_W = 70.0
OCC_ARRIVAL_PROB_PER_STEP = 1.0 / 36.0
PRE_BOILER_WINDOW_MIN = 105.0
PRE_MAX_WINDOW_MIN = 75.0
PRE_POST_HORIZON_STEPS = 18

_OAT_XP = np.array([0.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0, 108.0, 144.0], dtype=np.float64)
_ML_RAW_JSON = '{"oat":{"kind":"ridge","horizons":[3,6,12,24,48,72,108,144],"W":[[0.9158141167273754,-0.09073036758526234,0.013227032014964337,0.000616616736718999,-0.006289174564107695,-0.000986844807974169,0.12393269524343875,-0.034420116760038096,0.018980644026202767,0.0003621632531700968,0.0023424289338700977,0.0008172607267704509,-0.0005813789940386161,-0.0007869736078235581,0.022567677336026385,-0.021807025730762392,-0.01927172475545657,0.0018692819653749805],[1.6403799752698391,-0.21083830668800765,0.03360647540704486,0.0028462443936495586,-0.01905000665854306,-0.0023073210005687436,-0.1460963560851789,0.16117483056434506,0.026459743743259753,0.005331208440421207,0.006644559063979387,0.0022446147379971237,-0.001554567544853153,-0.002557041350688815,0.06828752844132838,-0.062474466379439944,-0.05682857024036987,0.004344182170792922],[1.9937391810305944,-0.3007717328068786,0.0690747286221698,0.011901555770681103,-0.05867303957833708,-0.005958444491852424,-0.12407568971026194,-0.06259398467852657,0.23145568305044667,0.024167303278301557,0.018535506551373346,0.0076710033969573195,-0.004195287574707608,-0.00766838922713957,0.20869873481775653,-0.17692961709906987,-0.167058065958982,-0.001577030956779305],[1.8387478821902776,-0.254715492668262,0.1082357284047212,0.032907657136762344,-0.143371656549692,-0.013474122163243618,-0.09992440136449106,-0.06318322065251826,0.004347562211679647,0.2592817354187246,0.044557025367904325,0.027469472659233066,-0.007220927442195549,-0.01645250514258268,0.5278455169105103,-0.34766791889410376,-0.3753335101171155,-0.10690026883505412],[1.8319727998931397,-0.17774009135217828,0.13039854012145544,0.06914513200569458,-0.3065933033298474,-0.02467367528644597,-0.14569339603751522,-0.056638535616072065,-0.047722949547827534,-0.007476088841869322,0.30023839693766846,0.08518928717589906,0.014384063471630374,-0.031832649712945846,1.22230881743258,-0.41279397850128163,-0.5166545113213947,-0.5362276073570459],[1.70398916584122,-0.1629706812646843,0.14890247491755365,0.09914290222447535,-0.4637172721792933,-0.030453993705646346,-0.18121489811737257,-0.06052066789134209,-0.03914968146311291,-0.07416979146869698,0.009443282039306052,0.3484075901802607,0.07905862287641667,-0.030829285903338024,1.8282027766125732,-0.09510136354822257,-0.20896341405483762,-0.8909773749022375],[1.4645341734850117,-0.11665153872744867,0.177728902776557,0.08380526217598952,-0.6325508915800434,-0.03618002927684309,-0.27309454910062,-0.04808347176887445,-0.03253876070722111,-0.09854820565208325,-0.07637192028073583,0.016596987348270163,0.3632104121051066,0.05805811224966199,2.1922016219871883,0.859256255425336,0.4402933650822813,-0.554560351643025],[1.2547602719705517,-0.08715004187215597,0.14744695810256966,0.01333556581057619,-0.6865832949361377,-0.04075635862204764,-0.40605210933590297,-0.02583116085564354,0.005014210711393281,-0.1192399359975168,-0.09472307402417074,-0.05969439666851057,0.011479259138285704,0.4173939813766121,1.681747496775965,1.8935472057312395,0.06314914817967951,0.15016202214305915]],"b":[0.0033576990632375628,0.007887882834264847,0.02045579071457391,0.04628990207159346,0.08491427408988193,0.10529183063093113,0.12475770596040653,0.13939476606022752]},"residual":{"kind":"ridge","clip":0.35,"W":[-0.1902391609977483,-0.016642665133868015,-0.00366749235946916,-0.012220218365539168,-0.006986140472394457,-0.010257097410326526,0.2660590178479213,0.014987559995183829,-0.00957532006462783,-0.0015843909366092467,-0.19666096745139014,-0.002042708098608086,0.007816386937341884,0.3089130216394301],"b":0.011970824415069695},"value":{"kind":"mlp","clip_min":0.0,"x_mean":[0.3756364576827465,0.11826581386747485,-0.02743393679435123,0.32997070825996777,-0.226765665530386,-0.46768128417967336,0.04290021390229565,-0.001150874664879294,-0.241886647516921,0.5698333333333313,0.06983333333333315,0.13333333333333333,0.30669082844696477,0.1534865059719121,0.03345615619966206,0.005781483526358644,0.0014170925204605974,8.02],"x_scale":[0.3327519869270191,0.5997234024274758,0.21621734095365353,0.4092803528496693,0.6922371824454197,0.8715545551374411,0.22075860423959084,0.5571368746508177,0.8308404704394781,0.3173127922408133,0.20685737168930174,0.3399346342394494,0.11318669639152533,0.056581904069722806,0.019886016995717362,0.004643688275302971,0.0017491752611527391,2.5178562310034707],"W1":[[-0.07856296814108402,0.0671796232263382,0.040944256937439104,-0.010445191212660939,-0.03702770147265839,-0.05625558533014582,-0.06773877593991551,0.06998953578546477,-0.05981731901790293,0.04274627152017567,-0.05074341934918325,0.04629446197366971,-0.015916009510864082,-0.024024372045849465,0.02593634927200254,-0.012745177299976594],[-0.05341585859327105,0.02077710621800537,0.05972753718967821,-0.0034047575151220063,0.04871005365648934,-0.05409175591314087,-0.053454039770729225,0.09561778044683517,0.020746393893584986,0.02890350242552173,-0.03021590881358522,0.025428742962687843,-0.024498023528169967,-0.09447997612194296,-0.0011433865861596537,-0.10838939003007202],[-0.017124458036588536,0.016868044503027518,0.10903276396569996,0.04676477801746153,0.04573615362026552,-0.04972101607519358,-0.12690218006945905,0.11575454657128147,-0.05752088682977705,0.1106487428826346,-0.11948233480409613,0.026555012787216017,0.02099222583483925,-0.0018492296500340134,0.013908717741813396,0.008604883911848424],[0.07316674984083285,0.12159430566303073,0.020722937468369604,0.10484880086248445,-0.07686235989396305,0.14409943765211172,-0.026755218094984535,0.016397358384372968,0.1417582335820189,-0.09008237079767595,-0.09696711404693233,0.04424915980904032,-0.1379992822799608,-0.17011333980129992,0.22540777624465458,-0.18306071180544187],[0.007499194604962283,0.18020727312227408,-0.1409277625217632,-0.04418706141947023,-0.21837343824617997,0.01568549475852605,0.24176268694189923,-0.08833177676290593,0.08446817252849893,-0.011914839894360436,0.07302346456451715,0.017408590699529755,-0.02407827172418058,-0.1273678666855952,0.14149730355080622,-0.12681048244004994],[0.01830608710115599,0.19988422376555134,-0.10365218375599793,-0.026597930217111414,-0.2954799972648748,0.0771817747006317,0.34589631899358,-0.04020110058980418,0.32369964847143967,-0.18166021198989596,0.09299695993477669,-0.03684226597956054,0.0010880153443477666,-0.21335183939880434,0.19222015432974776,-0.219047365093721],[-0.05085580391789226,0.029670923877299207,-0.002736731633655184,-0.024960649953969353,-0.04669982624746412,-0.009264197160488218,0.0888860652504617,-0.009320585011670095,-0.02563496711421134,0.06386082756613758,0.014593509022904681,0.047362066512867444,0.015200068328563547,-0.03717967829190773,-0.05104561684407784,-0.03800847987047242],[-0.14061578580291814,-0.09563997146235273,-0.01187463785317318,-0.0982815197181959,-0.04620582131982097,-0.13000467067345375,0.07466163148369291,0.0872758758398273,-0.09739130628803275,0.0627809322586315,0.042272884495935414,0.08303472994275773,0.05204295339329774,0.06622819683353229,-0.07791840005913275,0.04529488171104289],[-0.02872751284170777,0.20696856164049687,-0.11115242655007103,-0.05962129482733146,-0.28214714285805664,0.05007570093734246,0.2689854587522852,-0.001908625839907917,0.21809834233397613,-0.10606425114396964,0.0954594752987051,-0.013709585759068046,0.015727059385379886,-0.157866168754527,0.1860503743721573,-0.16520289828486853],[-0.1564329140758698,-0.08758239251917964,-0.14042470384390535,-0.2052778309768077,-0.1739039961485054,-0.2517598574453627,0.2608248525372715,-0.1799997698683646,-0.3333494298767964,0.36985730678710765,0.1641632219116736,0.16686000422805009,0.06370843929169553,0.11733308433732392,-0.20823893225758833,0.09989768986736393],[-0.08201610327491744,-0.03899206685289997,0.013563712862936313,-0.10024836010696413,-0.0037183646638086335,-0.10350089295378564,-0.04149321786040989,0.08214067862203775,-0.039833160623470504,0.06245493392655028,0.04792491271819137,0.1200502939432551,-0.01764014795746631,0.0517259251642239,-0.03698734721010415,0.03901309177581501],[-0.11963364369579513,-0.07017025376878476,0.0042611221291949,-0.1134518228831059,0.029869843777609453,-0.11417845323465813,-0.0017754681039273729,0.10760522621658411,-0.03268436980468469,0.061536379410714,0.062356501570531644,0.11772190176350047,-0.01790781437671366,0.04771421019383563,-0.07122587173556896,0.0291861618493974],[0.20661213454685534,-0.1817925053713988,-0.06168524949668986,0.10344905475721064,-0.11672896209920822,0.12405307756301874,-0.14591140994672644,-0.13961604485495074,-0.11839098749819181,0.15979812600196883,-0.029338799830179167,0.023441369554292074,-0.1279962208968706,0.061275133690006985,0.0881145019747267,0.06411711382497184],[0.2238593957911367,-0.2132784060694837,-0.13564875264202314,0.05137673187705854,-0.09858864321054407,0.05300487910329036,-0.16578967665419098,-0.17293845787435308,-0.2045501503347598,0.24618930057871097,0.009306279666276856,0.07406306433655682,-0.1508277937955591,0.07132252856526862,0.036723657851354084,0.06680206909542384],[0.05773835301952052,-0.01959632080019333,0.23682372158231416,0.1220727358660964,0.11301838990440136,-0.12902519609587093,-0.14376094331240832,0.059464675079738086,-0.003996378126139537,0.153498248598402,-0.10208629432088952,0.00539109323852274,-0.030607067335016953,-0.024439356012065122,-0.033605592971093494,-0.041706817782005606],[-0.06428093086682282,0.007212949040906617,-0.11906322671329927,-0.025721410233232614,-0.025062293571374367,0.04426164403416922,0.017450084680370986,0.032881719305486,0.0268853008762407,0.028029945510442057,-0.022271014658205402,0.07197676304699682,-0.045315274558297584,-0.03547217903623317,1.0689091788075952e-05,-0.04537938958875704],[0.18523714011732295,0.11607298272233271,-0.273358305289381,-0.007993837809838599,-0.14055231743164384,0.31585293849353674,-0.007347641221525911,-0.21491397910109084,-0.0022049370148613545,2.1059316636420516e-05,0.026105430843514747,0.07667192665900494,-0.10420671860398177,0.03136394989064266,0.24623638200905265,0.005945088119818343],[-0.07327609096727017,0.19112576297849895,-0.0253694137306992,-0.05098193582302175,0.10021704374434429,-0.0369740270054755,-0.0006599112775186799,0.026402059726032212,-0.08081998006159583,-0.015221978869114658,-0.0014709135967539452,0.005009311671657092,0.07433508866103802,0.015396658606679986,-0.04154287667824954,0.004511113393478084]],"b1":[-0.14078799728228267,0.7234890642738663,-0.500447303852393,-1.0489968203745361,-0.09676343842471145,-0.7055715093452102,1.167230562529799,0.7087459544287111,2.3247747450115757,-1.7662116712953724,0.8492862528328738,-0.04668660507471233,-0.7389905151553757,-0.016525707579466874,1.0151538285544135,0.15834241751384207],"W2":[0.40523671549772095,0.502075843798004,-0.5032478878501485,-0.41559747492845645,0.4789544764973694,-0.5551181514588246,-0.6415303388569821,-0.38142097607907705,-0.816962174227445,0.7058728386116672,0.3385140308113542,0.28705769995446023,-0.3349041539744174,-0.40245846563346205,-0.5362002448710963,-0.4186591120115465],"b2":1.2527962402783182},"prior":{"kind":"ridge","clip":0.35,"W":[[-0.02112638813239116,0.020497337516100902,0.0009905873885290835,-0.026258986810989735,-0.0003596615324144274,-0.21565687490489396,-0.22449258827409876,0.570782676413706],[-0.006839305642411305,0.02010603823987669,0.003725993649865055,-0.009645217690270323,-0.004784547871822103,-0.06421040948944877,-0.04541470898858769,0.2542273044963985]],"b":[0.2585520999026877,0.022899669654669448]}}'


def _prep_ml_models(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    prepped: dict[str, dict[str, Any]] = {}
    for name, m in raw.items():
        d: dict[str, Any] = {"kind": m.get("kind", "none")}
        if "horizons" in m:
            d["horizons"] = np.asarray(m["horizons"], dtype=np.float64)
        if d["kind"] == "ridge":
            d["W"] = np.asarray(m["W"], dtype=np.float64)
            d["b"] = np.asarray(m["b"], dtype=np.float64)
        elif d["kind"] == "mlp":
            d["x_mean"] = np.asarray(m["x_mean"], dtype=np.float64)
            d["x_scale"] = np.maximum(np.asarray(m["x_scale"], dtype=np.float64), 1e-12)
            d["W1"] = np.asarray(m["W1"], dtype=np.float64)
            d["b1"] = np.asarray(m["b1"], dtype=np.float64)
            d["W2"] = np.asarray(m["W2"], dtype=np.float64)
            d["b2"] = np.asarray(m["b2"], dtype=np.float64)
        else:
            d["out_dim"] = int(m.get("out_dim", len(m.get("horizons", [])) or 1))
        prepped[name] = d
    return prepped


_ML_MODELS = _prep_ml_models(json.loads(_ML_RAW_JSON))


def _ml_predict(
    X: np.ndarray,
    model: dict[str, Any],
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    """Evaluate exported Ridge, tanh-MLP, or none model in pure NumPy."""
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    kind = model.get("kind", "none")
    if kind == "none":
        out_dim = int(model.get("out_dim", 1))
        out = np.zeros(X2.shape[0], dtype=np.float64) if out_dim == 1 else np.zeros((X2.shape[0], out_dim), dtype=np.float64)
    elif kind == "ridge":
        W = model["W"]
        b = model["b"]
        out = (X2 @ W + float(b)) if W.ndim == 1 else (X2 @ W.T + b[None, :])
    elif kind == "mlp":
        Xs = (X2 - model["x_mean"][None, :]) / model["x_scale"][None, :]
        h = np.tanh(Xs @ model["W1"] + model["b1"][None, :])
        W2 = model["W2"]
        b2 = model["b2"]
        out = (h @ W2 + float(b2)) if W2.ndim == 1 else (h @ W2 + b2[None, :])
    else:
        raise ValueError(f"Unsupported model kind: {kind!r}")
    if clip_min is not None or clip_max is not None:
        out = np.clip(
            out,
            -np.inf if clip_min is None else float(clip_min),
            np.inf if clip_max is None else float(clip_max),
        )
    return out[0] if is_1d else out


ASHP_MAX_CAPACITY_W = 180000.0

_TUNE_DEFAULTS = {
    "horizon": 5,           # Multi-step MPC rollout steps during occupied period
    "hol_steps": 4,         # Workday 0-occupant fallback steps before holiday shutdown
    "margin_min": 0.015,    # Minimum Newsvendor comfort safety buffer (K)
    "margin_max": 0.28,     # Maximum Newsvendor comfort safety buffer (K)
    "err_floor": 0.02,     # Calibrated 1-step error floor (K)
    "use_ml_oat": 1,        # Offline-trained Ridge multi-horizon OAT forecaster (12h)
    "use_ml_res": 1,        # Offline-trained per-zone thermal residual model (balanced)
    "use_ml_val": 1,        # Offline-trained per-AHU terminal value function V_theta
    "use_ml_prior": 1,      # Offline-trained Day-1 thermal prior multiplier (u_ext, c_mass)
    "use_ml_oat12_daymax": 1,  # Blend 12h ML OAT peak forecast into oat_day_max
    "res_alpha": 0.5,       # Trust weight on bounded thermal residual
    "val_alpha": 0.25,      # Trust weight on deconfounded slab terminal value
    "fast_bias": 1,         # Gated dual-timescale disturbance observer on sustained same-sign error
    "tight_goal": 1,        # Adaptive t_goal offset proportional to err_ema
    "no_mfloor": 1,         # Drop redundant cold-day m_floor override
    "exact_tret": 1,        # Candidate flow-weighted return temp + low-load ASHP detection
    "thaw_v9": 1,           # Physics-invariant tau_rec_min-gated low-P thaw + early boiler prewarm
    "thaw_win": 360.0,      # Deep-freeze pre-thaw max lookahead (min before morning_start_hour)
    "thaw_p": 250.0,        # Low-pressure cap (Pa) during deep-freeze frozen-zone pre-thaw
    "thaw_tau": 240.0,      # Min required recovery time (min) to wake AHU early for deep-freeze thaw
    "thaw_zone": 6.0,       # Per-zone cold deficit (K) required to heat a specific zone during pre-thaw
    "ctrl_v9": 1,           # Exact EOD rem_occ_steps & post-19:00 tail fix
    "use_tank_drain": 1,    # All-climate EOD boiler tank drain
    "ood_v9": 1,            # Step-1 instant ASHP detection + holiday comfort_soon guard & Bayesian posterior
    "use_fine_p": 0,        # Extra static-pressure grid points
    "preheat_delay": 0,    # Keep v10 wake-up until delayed-start ablation wins broadly.
    "occupancy_prob": 0,   # Candidate startup probability weighting; enable only after ablation.
    "preheat_gate_530": 0, # Candidate hard AHU start floor at 05:30.
    "occupancy_zero": 0,   # Candidate zero-occupancy comfort gate.

    "use_shoulder_opt": 0,  # Candidate anti-fight search; enable only after ablation
    "htc_plan": 0,         # Horizon-to-close thermal planner; opt in only after its gates pass.
    "vent_aware": 0,       # Ventilation-aware marginal HVAC cost.
    "pulse_heat": 0,       # Intermittent high-output heating.
    "precool": 0,          # Night pre-cooling against future tariff and carbon.
}
try:
    _TUNE = {**_TUNE_DEFAULTS, **json.loads(os.environ.get("V12_TUNE", "{}"))}
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)


class TransferPolicy:
    """Offline ML (10-Building Scaled) + Dual-Timescale 2R2C + Deep-Freeze Thaw EMPC (v12)."""

    name = "v_12"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]
        self.field_names = list(building_meta_data["observation_field_names"])

        self.comfort_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = float(building_meta_data["morning_start_hour"])
        self.evening_start_hour = float(building_meta_data["evening_start_hour"])

        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt_norm.get("sample_mean", 295.0))
        self.zone_temp_std = float(zt_norm.get("sample_std", 5.0))

        oat_norm = obs_norm.get("outside_air_temperature_sensor", {})
        self.oat_mean = float(oat_norm.get("sample_mean", 295.0))
        self.oat_std = float(oat_norm.get("sample_std", 10.0))

        act_norm = building_meta_data.get("action_normalization_metadata", {})
        self.sup_air_min, self.sup_air_max = self._get_action_range(
            act_norm, "supply_air_temperature_setpoint", DEF_SUP_AIR_MIN_K, DEF_SUP_AIR_MAX_K
        )
        self.static_p_min, self.static_p_max = self._get_action_range(
            act_norm, "supply_air_static_pressure_setpoint", 0.0, MAX_STATIC_PRESSURE_PA
        )
        self.water_min, self.water_max = self._get_action_range(
            act_norm, "supply_water_temperature_setpoint", DEF_WATER_MIN_K, DEF_WATER_MAX_K
        )
        self.dp_min, self.dp_max = self._get_action_range(
            act_norm, "differential_pressure_setpoint", DEF_DP_MIN_BAR, DEF_DP_MAX_BAR
        )

        # Static ASHP detection hint from metadata (also detected online via tank step response)
        self.is_ashp = any("ashp" in str(k).lower() for k in self.field_names) or any(
            "ashp" in str(k).lower() for k in act_norm.keys()
        )
        self.last_water_sp_cmd: float | None = None

        self._build_index_tables()
        self._init_thermal_model_and_observer()
        self._build_ahu_search_grids()

        self.step_count = 0
        self.prev_oat = 293.0
        self.d_oat_ema = 0.0
        self.prev_water_temp = 340.0
        self.oat_hist_24h: deque[float] = deque(maxlen=289)
        self.reheat_avg_w = 0.0
        self._hour_f = 6.0

        # Scale-invariant occupancy tracking
        self.min_occ_obs = float("inf")
        self.max_occ_obs = float("-inf")
        self.zero_occ_ref = float("inf")
        self.seen_noncomfort = False
        self.workday_zero_occ_steps = 0
        self.workday_seen_occ = False
        self.last_day_idx = -1
        self.occ_per_zone_est = 1.5
        self.est_total_occ = max(10, int(round(1.5 * self.num_zones)))

        # 2-step causal history for 1-step zone sensor lag compensation:
        # obs_s measures T_air(end of step s-2), while hws/oat are at step s.
        self.hist_km1: dict[str, Any] | None = None
        self.hist_km2: dict[str, Any] | None = None
        self.prev_ahu_on = np.zeros(self.num_ahus, dtype=np.int32)
        self.prev_ahu_t_ret = np.full(self.num_ahus, 294.0, dtype=np.float64)
        self.prev_zone_f_act = np.zeros(self.num_zones, dtype=np.float64)

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    @staticmethod
    def _get_action_range(
        act_norm: Mapping[str, Any],
        substring: str,
        default_min: float,
        default_max: float,
    ) -> tuple[float, float]:
        for k, v in act_norm.items():
            if substring in k and isinstance(v, Mapping):
                lo = float(v.get("min_native_value", default_min))
                hi = float(v.get("max_native_value", default_max))
                if hi > lo:
                    return lo, hi
        return default_min, default_max

    def _find_obs(self, name: str) -> int | None:
        return self._field_to_idx.get(name)

    def _build_index_tables(self) -> None:
        self._field_to_idx = {name: i for i, name in enumerate(self.field_names)}

        self.hod_sin_idx = self._find_obs("hod_sin_000")
        self.hod_cos_idx = self._find_obs("hod_cos_000")
        self.dow_sin_idx = self._find_obs("dow_sin_000")
        self.dow_cos_idx = self._find_obs("dow_cos_000")
        self.comfort_now_idx = self._find_obs("comfort_mode_now")
        self.comfort_soon_idx = self._find_obs("comfort_mode_soon")
        self.num_occ_idx = self._find_obs("num_occupants")
        self.hws_temp_sensor_idx = self._find_obs("hws_supply_water_temperature_sensor")

        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.num_ahus = min(len(self.temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.num_ahus]

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_dp_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.num_ahus else None
        )
        self.water_discrete_idx = self.n_discrete - 1

        self.zones: list[dict[str, Any]] = []
        self.ahu_controllers: list[dict[str, Any]] = []

        for a_idx, ahu_id in enumerate(ahu_ids):
            rooms = self.ahu_zone_assignments[ahu_id]
            zone_local_indices: list[int] = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                temp_obs_idx = self._find_obs(f"{vav_id}_zone_air_temperature_sensor")
                if temp_obs_idx is None:
                    continue
                act_map = self.zone_action_indices.get(vav_id, {})
                z_idx = len(self.zones)
                self.zones.append(
                    {
                        "z_idx": z_idx,
                        "ahu_idx": a_idx,
                        "room_id": room,
                        "room_num": self._numeric_suffix(room),
                        "vav_id": vav_id,
                        "temp_obs_idx": temp_obs_idx,
                        "heat_sp_idx": self._find_obs(
                            f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"
                        ),
                        "cool_sp_idx": self._find_obs(
                            f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"
                        ),
                        "damper_act_idx": act_map.get("supply_air_damper_percentage_command"),
                        "reheat_act_idx": act_map.get("reheat_valve_percentage_command"),
                    }
                )
                zone_local_indices.append(z_idx)

            oat_idx = self._find_obs(f"ahs_{ahu_id}_outside_air_temperature_sensor")
            self.ahu_controllers.append(
                {
                    "ahu_idx": a_idx,
                    "ahu_id": ahu_id,
                    "temp_act_idx": self.temp_indices[a_idx],
                    "pressure_act_idx": (
                        self.pressure_indices[a_idx]
                        if a_idx < len(self.pressure_indices)
                        else None
                    ),
                    "recirc_act_idx": (
                        self.recirculation_indices[a_idx]
                        if a_idx < len(self.recirculation_indices)
                        else None
                    ),
                    "run_discrete_idx": a_idx,
                    "oat_obs_idx": oat_idx,
                    "zone_indices": np.asarray(zone_local_indices, dtype=np.int32),
                }
            )

        self.num_zones = len(self.zones)

        self.global_oat_idx = next(
            (c["oat_obs_idx"] for c in self.ahu_controllers if c["oat_obs_idx"] is not None),
            None,
        )
        if self.global_oat_idx is None:
            for i, name in enumerate(self.field_names):
                if "outside_air_temperature" in name:
                    self.global_oat_idx = i
                    break

        self._z_temp_obs = np.asarray([z["temp_obs_idx"] for z in self.zones], dtype=np.int32)
        self._z_ahu_idx = np.asarray([z["ahu_idx"] for z in self.zones], dtype=np.int32)
        self._z_damper_act = [z["damper_act_idx"] for z in self.zones]
        self._z_reheat_act = [z["reheat_act_idx"] for z in self.zones]
        self._z_heat_sp = [z["heat_sp_idx"] for z in self.zones]
        self._z_cool_sp = [z["cool_sp_idx"] for z in self.zones]

    def _extract_geometry_priors(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract floor area, exterior wall area, interior wall area, and inter-zone wall adjacency matrix."""
        areas = np.full(self.num_zones, 65.0, dtype=np.float64)
        ext_wall_areas = np.full(self.num_zones, 20.0, dtype=np.float64)
        adj_wall_area = np.zeros((self.num_zones, self.num_zones), dtype=np.float64)

        grid = self.metadata.get("zone_map")
        if grid is None:
            grid = self.metadata.get("floor_plan")
        if grid is None or _scipy_ndimage is None or self.num_zones == 0:
            return areas, ext_wall_areas, np.zeros(self.num_zones, dtype=np.float64), adj_wall_area

        try:
            arr = np.asarray(grid)
            if arr.ndim != 2:
                return areas, ext_wall_areas, np.zeros(self.num_zones, dtype=np.float64), adj_wall_area

            interior = arr == 0
            exterior = arr == 2
            labeled, n_comp = _scipy_ndimage.label(interior)
            if n_comp <= 0:
                return areas, ext_wall_areas, np.zeros(self.num_zones, dtype=np.float64), adj_wall_area

            ext_border = _scipy_ndimage.binary_dilation(exterior, iterations=2) & interior
            ext_outer = _scipy_ndimage.binary_dilation(exterior, iterations=3) & interior
            cv_size_m = 0.2
            cv_area_m2 = cv_size_m * cv_size_m
            wall_height_m = 3.0
            edge_wall_m2 = cv_size_m * wall_height_m

            comp_sizes = np.bincount(labeled.ravel())
            comp_ext_b = np.bincount(labeled[ext_border].ravel(), minlength=n_comp + 1)
            comp_ext_o = np.bincount(labeled[ext_outer].ravel(), minlength=n_comp + 1)

            comp_to_z = np.full(n_comp + 1, -1, dtype=np.int32)
            for i, z in enumerate(self.zones):
                rnum = z["room_num"]
                if 1 <= rnum <= n_comp and comp_sizes[rnum] > 0:
                    comp_to_z[rnum] = i
                    areas[i] = max(18.0, float(comp_sizes[rnum]) * cv_area_m2)
                    ext_px = 0.65 * float(comp_ext_b[rnum]) + 0.35 * float(comp_ext_o[rnum])
                    ext_len_m = ext_px * cv_size_m * 0.45
                    ext_wall_areas[i] = max(0.0, ext_len_m * wall_height_m)

            wall = arr == 1
            for shift_fn in (
                lambda: (labeled[:, :-2], labeled[:, 2:], wall[:, 1:-1]),
                lambda: (labeled[:-2, :], labeled[2:, :], wall[1:-1, :]),
                lambda: (labeled[:, :-3], labeled[:, 3:], wall[:, 1:-2] & wall[:, 2:-1]),
                lambda: (labeled[:-3, :], labeled[3:, :], wall[1:-2, :] & wall[2:-1, :]),
            ):
                ca, cb, mid = shift_fn()
                valid = mid & (ca > 0) & (cb > 0) & (ca != cb)
                if np.any(valid):
                    za = comp_to_z[ca[valid]]
                    zb = comp_to_z[cb[valid]]
                    ok = (za >= 0) & (zb >= 0) & (za != zb)
                    if np.any(ok):
                        np.add.at(adj_wall_area, (za[ok], zb[ok]), edge_wall_m2)
                        np.add.at(adj_wall_area, (zb[ok], za[ok]), edge_wall_m2)

            np.fill_diagonal(adj_wall_area, 0.0)
        except Exception:
            pass

        int_wall_areas = np.sum(adj_wall_area, axis=1)
        return areas, ext_wall_areas, int_wall_areas, adj_wall_area

    def _refresh_adj_conductance(self) -> None:
        if self.num_zones == 0:
            self.adj_g = np.zeros((0, 0), dtype=np.float64)
            self.adj_g_sum = np.zeros(0, dtype=np.float64)
            return
        u_pair = 0.5 * (self.u_int[:, None] + self.u_int[None, :])
        self.adj_g = u_pair * self.adj_wall_area
        np.fill_diagonal(self.adj_g, 0.0)
        self.adj_g_sum = np.sum(self.adj_g, axis=1)

    def _init_thermal_model_and_observer(self) -> None:
        """Initialize coupled multi-zone 2R2C priors, RLS matrices, and Kalman state."""
        (
            self.zone_area,
            self.zone_ext_area,
            self.zone_int_wall_area,
            self.adj_wall_area,
        ) = self._extract_geometry_priors()

        self.c_air = np.clip(self.zone_area * 5.5e3, 8.0e4, 2.5e6)
        self.c_air_min = np.clip(self.zone_area * 3.0e3, 4.5e4, 1.2e6)
        self.c_air_max = np.clip(self.zone_area * 1.8e4, 3.0e5, 6.0e6)

        self.c_mass = np.clip(self.zone_area * 6.5e4, 9.0e5, 2.2e7)
        self.c_mass_min = np.clip(self.zone_area * 2.5e4, 4.0e5, 8.0e6)
        self.c_mass_max = np.clip(self.zone_area * 2.4e5, 3.5e6, 6.5e7)

        self.g_am = np.clip(self.zone_area * 11.0 + self.zone_int_wall_area * 2.5, 180.0, 6500.0)
        self.g_am_min = np.clip(self.zone_area * 4.0, 60.0, 2000.0)
        self.g_am_max = np.clip(self.zone_area * 30.0, 400.0, 15000.0)

        self.u_ext = np.clip(self.zone_ext_area * 1.45, 0.5, 600.0)
        self.u_ext_min = np.maximum(0.2, self.zone_ext_area * 0.30)
        self.u_ext_max = np.maximum(40.0, self.zone_ext_area * 10.0 + 25.0)

        self.u_int = np.full(self.num_zones, 0.45, dtype=np.float64)
        self.u_int_min = np.full(self.num_zones, 0.05, dtype=np.float64)
        self.u_int_max = np.full(self.num_zones, 2.50, dtype=np.float64)
        self._refresh_adj_conductance()

        # Precompute static AHU cross-zone adjacency masks for fast intra-AHU rollout
        for ctrl in self.ahu_controllers:
            zi = ctrl["zone_indices"]
            ctrl["adj_sub"] = self.adj_g[np.ix_(zi, zi)].copy() if len(zi) > 0 else np.zeros((0, 0))

        self.q_bias = np.zeros(self.num_zones, dtype=np.float64)
        self.q_bias_limit = np.clip(self.zone_area * 12.0, 200.0, 1200.0)
        self._consec_active = np.zeros(self.num_zones, dtype=np.int32)
        self._prev_innov = np.zeros(self.num_zones, dtype=np.float64)
        self.te_est = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.prev_ta_res = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.off_steps_ahu = np.zeros(self.num_ahus, dtype=np.float64)
        self._ext_ratio = np.clip(self.zone_ext_area / np.maximum(self.zone_area, 1.0), 0.0, 2.0)
        self._int_ratio = np.clip(self.zone_int_wall_area / np.maximum(self.zone_area, 1.0), 0.0, 4.0)
        self._num_floors = int(self.metadata.get("num_floors", 1))
        self._prior_ta_hist: list[np.ndarray] = []
        self._prior_oat_hist: list[float] = []
        self._prior_applied = False

        self.rls_theta0 = np.column_stack(
            [self.c_air / 1.0e5, self.g_am / 1.0e2, self.u_ext / 10.0, self.u_int]
        )
        self.rls_theta_min = np.column_stack(
            [self.c_air_min / 1.0e5, self.g_am_min / 1.0e2, self.u_ext_min / 10.0, self.u_int_min]
        )
        self.rls_theta_max = np.column_stack(
            [self.c_air_max / 1.0e5, self.g_am_max / 1.0e2, self.u_ext_max / 10.0, self.u_int_max]
        )
        self.rls_theta = self.rls_theta0.copy()
        p0_diag = np.maximum(1e-2, (0.5 * self.rls_theta0) ** 2)
        self.rls_P0 = np.zeros((self.num_zones, 4, 4), dtype=np.float64)
        for d in range(4):
            self.rls_P0[:, d, d] = p0_diag[:, d]
        self.rls_P = self.rls_P0.copy()

        self.x_lag_air = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.x_lag_mass = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.t_air_est = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.t_mass_est = np.full(self.num_zones, 294.0, dtype=np.float64)

        self.kalman_P = np.zeros((self.num_zones, 2, 2), dtype=np.float64)
        self.kalman_P[:, 0, 0] = 0.25
        self.kalman_P[:, 1, 1] = 1.5
        self.kf_q_air = 0.025
        self.kf_q_mass = 0.020
        self.kf_r_meas = 1e-4

        self.err_ema = np.full(self.num_zones, 0.14, dtype=np.float64)
        self._k_ahus = max(1, self.num_ahus)

    def _energy_weights(
        self, hour_f: float, is_weekday: bool, oat_k: float
    ) -> tuple[float, float]:
        """Exact reward cost + carbon weights per Watt for electricity and heating source."""
        h_idx = int(hour_f) % 24
        p_e = float(WEEKDAY_ELEC_CENTS[h_idx] if is_weekday else WEEKEND_ELEC_CENTS[h_idx])
        c_e = float(ELEC_CARBON_KG_MWH[h_idx])
        max_cost = ELEC_SCALE_PER_AHU * p_e + GAS_SCALE_PER_AHU * GAS_EQUIV_CENTS_KWH
        max_carb = ELEC_SCALE_PER_AHU * c_e + GAS_SCALE_PER_AHU * GAS_CARBON_KG_MWH
        w_elec = (0.2 * p_e / max_cost + 0.2 * c_e / max_carb) / self._k_ahus
        if self.is_ashp:
            # Matches air_source_heat_pump.py: nominal_cop=3.2 at 7 C, slope 0.05/K, clamped [1.0, 5.0]
            cop_ashp = float(np.clip(3.2 + ((oat_k - 273.15) - 7.0) * 0.05, 1.0, 5.0))
            w_heat = w_elec / cop_ashp
        else:
            w_heat = (
                0.2 * GAS_EQUIV_CENTS_KWH / max_cost + 0.2 * GAS_CARBON_KG_MWH / max_carb
            ) / self._k_ahus
        return w_elec, w_heat

    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
        """Causal multi-horizon ML OAT forecaster with 24h diurnal + trend fallback."""
        if n_steps <= 0:
            return np.empty(0, dtype=np.float64)
        ks = np.arange(1, n_steps + 1, dtype=np.float64)
        oat_m = _ML_MODELS.get("oat")
        if (
            int(_TUNE["use_ml_oat"])
            and oat_m is not None
            and oat_m.get("kind", "none") != "none"
            and len(self.oat_hist_24h) >= 289
        ):
            h = np.asarray(self.oat_hist_24h, dtype=np.float64)
            win_288 = h[-288:]
            mean_24 = float(np.mean(win_288))
            std_24 = float(np.std(win_288))
            yb = float(h[-289])
            hod_rad = ((self._hour_f % 24.0) / 24.0) * (2.0 * math.pi)
            hz_list = oat_m.get("horizons", _OAT_XP[1:])
            x = np.array(
                [
                    oat_now - float(h[-4]),
                    oat_now - float(h[-13]),
                    oat_now - float(h[-37]),
                    oat_now - float(h[-73]),
                    oat_now - mean_24,
                    std_24,
                    *[float(h[-289 + int(hz)]) - yb for hz in hz_list],
                    math.sin(hod_rad),
                    math.cos(hod_rad),
                    math.sin(2.0 * hod_rad),
                    math.cos(2.0 * hod_rad),
                ],
                dtype=np.float64,
            )
            pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()
            xp = np.concatenate([[0.0], hz_list])
            delta = np.interp(ks, xp, np.concatenate(([0.0], pred_h)))
        elif len(self.oat_hist_24h) >= 288:
            trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
            idx_k = np.minimum(len(hist_arr) - 1, ks.astype(np.int32))
            diurnal_delta = hist_arr[idx_k] - hist_arr[0]
            delta = 0.35 * trend_delta + 0.65 * diurnal_delta
        else:
            delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
        return oat_now + np.clip(delta, -max_delta, max_delta)

    def _predict_ml_res(
        self,
        zi: np.ndarray | None,
        ta: np.ndarray,
        tm: np.ndarray,
        te: np.ndarray,
        oat: float,
        ta_full: np.ndarray,
        g_air: np.ndarray,
        q_rh: np.ndarray,
        k_base: np.ndarray,
        is_comf: bool,
        hour_f: float,
        d_ta_prev: np.ndarray,
        off_z: np.ndarray,
        err_ema_z: np.ndarray,
    ) -> np.ndarray:
        """Pure-NumPy per-zone thermal residual prediction, clamped to [-0.35, 0.35] K."""
        res_m = _ML_MODELS.get("residual")
        alpha = float(_TUNE["res_alpha"])
        if (
            not int(_TUNE["use_ml_res"])
            or alpha <= 0.0
            or res_m is None
            or res_m.get("kind", "none") == "none"
            or len(ta) == 0
        ):
            return np.zeros(len(ta), dtype=np.float64)
        adj_rows = self.adj_g if zi is None else self.adj_g[zi]
        adj_s = np.sum(adj_rows, axis=1)
        t_nbr = np.where(adj_s > 1e-6, (adj_rows @ ta_full) / np.maximum(adj_s, 1e-6), ta)
        ext_r = self._ext_ratio if zi is None else self._ext_ratio[zi]
        int_r = self._int_ratio if zi is None else self._int_ratio[zi]
        hod_rad = (float(hour_f) / 24.0) * (2.0 * math.pi)
        n_loc = len(ta)
        X = np.column_stack(
            [
                (ta - tm) / 5.0,
                (ta - te) / 10.0,
                (ta - float(oat)) / 20.0,
                (ta - t_nbr) / 5.0,
                ext_r,
                int_r,
                np.clip(g_air / np.maximum(k_base, 1.0), 0.0, 5.0),
                np.clip(q_rh / np.maximum(k_base * 5.0, 1.0), 0.0, 3.0),
                np.full(n_loc, 1.0 if is_comf else 0.0, dtype=np.float64),
                np.clip(off_z / 72.0, 0.0, 2.0),
                np.clip(err_ema_z, 0.0, 1.5),
                np.full(n_loc, math.sin(hod_rad), dtype=np.float64),
                np.full(n_loc, math.cos(hod_rad), dtype=np.float64),
                np.clip(d_ta_prev, -3.0, 3.0) / 2.0,
            ]
        )
        return alpha * _ml_predict(X, res_m, clip_min=-0.35, clip_max=0.35)

    def _future_tariff_seq(
        self, hour_f: float, day_i: int, oat_seq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact time-varying (w_elec, w_heat) sequences for k=1..len(oat_seq)."""
        dt_h = DT_SEC / 3600.0
        n = len(oat_seq)
        we = np.empty(n, dtype=np.float64)
        wh = np.empty(n, dtype=np.float64)
        for k in range(n):
            h_tot = hour_f + (k + 1) * dt_h
            d_k = (day_i + int(h_tot // 24.0)) % 7
            we[k], wh[k] = self._energy_weights(h_tot % 24.0, d_k < 5, float(oat_seq[k]))
        return we, wh

    def _build_ahu_search_grids(self) -> None:
        self._p_anchors = np.array([200.0, 360.0, 750.0, 1400.0, 2000.0], dtype=np.float64)
        self._t_cmd_base = np.array(
            [self.sup_air_min, 287.5, 290.5, 294.0, self.sup_air_max], dtype=np.float64
        )
        self._p_min_eff = float(max(MIN_STATIC_PRESSURE_PA, self.static_p_min))
        self._p_max_eff = float(max(self._p_min_eff, self.static_p_max))
        self._p_anchors = np.clip(self._p_anchors, self._p_min_eff, self._p_max_eff)
        self._t_cmd_base = np.clip(self._t_cmd_base, self.sup_air_min, self.sup_air_max)

    @staticmethod
    def _to_kelvin(val: float, mean: float, std: float) -> float:
        if not math.isfinite(val):
            return mean
        if val > 150.0:
            return val
        return val * std + mean

    def _decode_time(self, obs: np.ndarray) -> tuple[float, int]:
        hour_f = 12.0
        day_i = 0
        if self.hod_sin_idx is not None and self.hod_cos_idx is not None:
            ang = math.atan2(float(obs[self.hod_sin_idx]), float(obs[self.hod_cos_idx]))
            if ang < 0.0:
                ang += 2.0 * math.pi
            hour_f = (24.0 * ang / (2.0 * math.pi)) % 24.0
        if self.dow_sin_idx is not None and self.dow_cos_idx is not None:
            ang = math.atan2(float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx]))
            if ang < 0.0:
                ang += 2.0 * math.pi
            day_i = int(round(7.0 * ang / (2.0 * math.pi))) % 7
        return hour_f, day_i

    def _read_custom_zone_bands(
        self, obs: np.ndarray, default_lo: float, default_hi: float, comfort_end: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        lo = np.full(self.num_zones, default_lo, dtype=np.float64)
        hi = np.full(self.num_zones, default_hi, dtype=np.float64)
        if not comfort_end:
            return lo, hi
        for i in range(self.num_zones):
            l_idx = self._z_heat_sp[i]
            h_idx = self._z_cool_sp[i]
            if l_idx is not None and h_idx is not None:
                lv = float(obs[l_idx])
                hv = float(obs[h_idx])
                if math.isfinite(lv) and math.isfinite(hv) and 250.0 < lv < hv < 330.0:
                    is_std_comfort = abs(lv - self.comfort_window[0]) < 1e-3 and abs(hv - self.comfort_window[1]) < 1e-3
                    is_std_eco = abs(lv - self.eco_window[0]) < 1e-3 and abs(hv - self.eco_window[1]) < 1e-3
                    if (not is_std_comfort) and (not is_std_eco):
                        lo[i] = lv
                        hi[i] = hv
        return lo, hi

    def _update_occupancy_state(
        self, obs: np.ndarray, day_i: int, comfort_now: bool
    ) -> bool:
        """Scale-invariant occupancy & US-holiday tracker + per-zone occupant count estimate."""
        if day_i != self.last_day_idx:
            self.last_day_idx = day_i
            self.workday_zero_occ_steps = 0
            self.workday_seen_occ = False

        if self.num_occ_idx is None:
            self.occ_per_zone_est = 1.5 if comfort_now else 0.0
            return comfort_now

        occ_raw = float(obs[self.num_occ_idx])
        if not math.isfinite(occ_raw):
            self.occ_per_zone_est = 1.5 if comfort_now else 0.0
            return comfort_now

        if occ_raw < self.min_occ_obs:
            self.min_occ_obs = occ_raw
        if occ_raw > self.max_occ_obs:
            self.max_occ_obs = occ_raw

        if not comfort_now:
            self.seen_noncomfort = True
            if occ_raw < self.zero_occ_ref:
                self.zero_occ_ref = occ_raw

        if self.seen_noncomfort or (self.max_occ_obs > self.min_occ_obs + 1e-4):
            zero_floor = min(self.min_occ_obs, self.zero_occ_ref)
            has_people = occ_raw > (zero_floor + 1e-4)
            if not has_people:
                self.occ_per_zone_est = 0.0
            elif occ_raw > 2.5:
                self.occ_per_zone_est = max(0.2, occ_raw / max(1, self.num_zones))
                self.est_total_occ = max(self.est_total_occ, int(round(occ_raw)))
            else:
                span = max(1e-4, self.max_occ_obs - zero_floor)
                ratio = float(np.clip((occ_raw - zero_floor) / span, 0.0, 1.0))
                self.occ_per_zone_est = 1.5 * ratio
        else:
            has_people = comfort_now
            self.occ_per_zone_est = 1.5 if comfort_now else 0.0

        if comfort_now:
            if has_people:
                self.workday_seen_occ = True
                self.workday_zero_occ_steps = 0
            else:
                self.workday_zero_occ_steps += 1
        return has_people

    # Coupled Multi-Zone 2R2C Physics & Regularized RLS Observer
    def _implicit_coeffs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cm_dt = self.c_mass / DT_SEC
        denom_m = cm_dt + self.g_am
        g_m_eff = (cm_dt * self.g_am) / denom_m
        gamma_m = self.g_am / denom_m
        k_base = (self.c_air / DT_SEC) + g_m_eff + self.u_ext + self.adj_g_sum
        return g_m_eff, gamma_m, k_base

    def _step_2state_implicit(
        self,
        ta: np.ndarray,
        tm: np.ndarray,
        oat: float,
        q_int: np.ndarray,
        g_air: np.ndarray,
        t_sup: np.ndarray,
        q_rh: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        ca_dt = self.c_air / DT_SEC
        q_inter_in = self.adj_g @ ta
        numer = (
            ca_dt * ta
            + g_m_eff * tm
            + self.u_ext * oat
            + q_inter_in
            + q_int
            + self.q_bias
            + q_rh
            + g_air * t_sup
        )
        ta_next = numer / (k_base + g_air)
        tm_next = (1.0 - gamma_m) * tm + gamma_m * ta_next
        return ta_next, tm_next

    def _observer_step(self, t_meas: np.ndarray) -> None:
        if self.step_count == 0 or self.hist_km1 is None:
            self.x_lag_air = t_meas.copy()
            self.x_lag_mass = t_meas.copy()
            self.t_air_est = t_meas.copy()
            self.t_mass_est = t_meas.copy()
            return

        if self.step_count == 1 or self.hist_km2 is None:
            self.x_lag_air = t_meas.copy()
            self.x_lag_mass = t_meas.copy()
            h1 = self.hist_km1
            ta_now, tm_now = self._step_2state_implicit(
                ta=self.x_lag_air,
                tm=self.x_lag_mass,
                oat=h1["oat"],
                q_int=h1["q_int"],
                g_air=h1["g_air"],
                t_sup=h1["t_sup"],
                q_rh=h1["q_rh"],
            )
            self.t_air_est = ta_now
            self.t_mass_est = tm_now
            return

        h2 = self.hist_km2
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        ca_dt = self.c_air / DT_SEC
        g2 = h2["g_air"]
        k_tot = k_base + g2

        x_prev_air = self.x_lag_air.copy()
        x_prev_mass = self.x_lag_mass.copy()
        ta_pred, tm_pred = self._step_2state_implicit(
            ta=x_prev_air,
            tm=x_prev_mass,
            oat=h2["oat"],
            q_int=h2["q_int"],
            g_air=g2,
            t_sup=h2["t_sup"],
            q_rh=h2["q_rh"],
        )
        if int(_TUNE["use_ml_res"]) and "te_est" in h2:
            ta_pred = ta_pred + self._predict_ml_res(
                None, x_prev_air, x_prev_mass, h2["te_est"], h2["oat"], x_prev_air,
                g2, h2["q_rh"], k_base, h2["is_comf"], h2["hour_f"],
                h2["d_ta_prev"], h2["off_z"], self.err_ema,
            )

        innov = np.clip(t_meas - ta_pred, -6.0, 6.0)

        err_floor = float(_TUNE["err_floor"]) if int(_TUNE["tight_goal"]) else 0.04
        active_z = (g2 > 20.0) | (np.abs(h2["q_rh"]) > 200.0)
        self.err_ema = np.where(active_z, 0.90 * self.err_ema + 0.10 * np.abs(innov), self.err_ema)
        self.err_ema = np.clip(self.err_ema, err_floor, 1.2)

        a11 = ca_dt / k_tot
        a12 = g_m_eff / k_tot
        a21 = gamma_m * a11
        a22 = (1.0 - gamma_m) + gamma_m * a12

        p00 = self.kalman_P[:, 0, 0]
        p01 = self.kalman_P[:, 0, 1]
        p11 = self.kalman_P[:, 1, 1]

        ap00 = a11 * p00 + a12 * p01
        ap01 = a11 * p01 + a12 * p11
        ap10 = a21 * p00 + a22 * p01
        ap11 = a21 * p01 + a22 * p11

        pp00 = ap00 * a11 + ap01 * a12 + self.kf_q_air
        pp01 = ap00 * a21 + ap01 * a22
        pp11 = ap10 * a21 + ap11 * a22 + self.kf_q_mass

        s_inv = 1.0 / (pp00 + self.kf_r_meas)
        k0 = pp00 * s_inv
        k1 = pp01 * s_inv

        self.x_lag_air = ta_pred + k0 * innov
        self.x_lag_mass = tm_pred + k1 * innov

        self.kalman_P[:, 0, 0] = np.maximum(1e-5, (1.0 - k0) * pp00)
        self.kalman_P[:, 0, 1] = (1.0 - k0) * pp01
        self.kalman_P[:, 1, 0] = self.kalman_P[:, 0, 1]
        self.kalman_P[:, 1, 1] = np.maximum(1e-4, pp11 - k1 * pp01)

        # Stage 1b: Vectorized Regularized RLS Parameter Identification
        cm_dt = self.c_mass / DT_SEC
        alpha_m = cm_dt / (cm_dt + self.g_am)
        y_w = h2["q_rh"] + g2 * (h2["t_sup"] - t_meas) + h2["q_int"] + self.q_bias
        adj_ta_diff = np.sum(self.adj_wall_area, axis=1) * t_meas - (self.adj_wall_area @ x_prev_air)
        phi = np.column_stack(
            [
                ((t_meas - x_prev_air) / DT_SEC) * 1.0e5,
                alpha_m * (t_meas - x_prev_mass) * 1.0e2,
                (t_meas - h2["oat"]) * 10.0,
                adj_ta_diff,
            ]
        )
        err_w = y_w - np.sum(phi * self.rls_theta, axis=1)
        r_rls = (25.0 * np.maximum(20.0, self.zone_area)) ** 2
        p_phi = np.einsum("zij,zj->zi", self.rls_P, phi)
        quad = np.sum(phi * p_phi, axis=1)
        valid_rls = (
            (np.abs(innov) < 3.0)
            & (np.abs(err_w) < 120.0 * self.zone_area)
            & (quad > 1e-4 * r_rls)
        )
        if np.any(valid_rls):
            lam = 0.994
            denom_r = lam * r_rls + quad
            k_rls = p_phi / np.maximum(denom_r, 1e-6)[:, None]
            d_theta = np.clip(
                k_rls * err_w[:, None] + 2e-4 * (self.rls_theta0 - self.rls_theta),
                -0.12 * self.rls_theta,
                0.12 * self.rls_theta,
            )
            theta_cand = np.clip(
                self.rls_theta + d_theta,
                self.rls_theta_min,
                self.rls_theta_max,
            )
            p_cand = (self.rls_P - np.einsum("zi,zj->zij", k_rls, p_phi)) / lam
            p_cand = 0.5 * (p_cand + np.swapaxes(p_cand, 1, 2))
            p_cand = 0.996 * p_cand + 0.004 * self.rls_P0

            mask_v = valid_rls[:, None]
            self.rls_theta = np.where(mask_v, theta_cand, self.rls_theta)
            self.rls_P = np.where(valid_rls[:, None, None], p_cand, self.rls_P)

            self.c_air = self.rls_theta[:, 0] * 1.0e5
            self.g_am = self.rls_theta[:, 1] * 1.0e2
            self.u_ext = self.rls_theta[:, 2] * 10.0
            self.u_int = self.rls_theta[:, 3]
            self._refresh_adj_conductance()
            for ctrl in self.ahu_controllers:
                zi = ctrl["zone_indices"]
                ctrl["adj_sub"] = self.adj_g[np.ix_(zi, zi)].copy() if len(zi) > 0 else np.zeros((0, 0))

        # Stage 1c: Slow slab capacitance adaptation (C_mass) during quiet drift
        dt_m = x_prev_mass - ta_pred
        in_steady = np.abs(innov) < 1.5
        mask_m = (np.abs(dt_m) > 2.0) & (g2 < 120.0) & in_steady
        if np.any(mask_m):
            cm_dt_m = self.c_mass[mask_m] / DT_SEC
            denom_m = cm_dt_m + self.g_am[mask_m]
            dg_dcm = (self.g_am[mask_m] ** 2) / (denom_m ** 2 * DT_SEC)
            grad_cm = dt_m[mask_m] * dg_dcm / k_tot[mask_m]
            gm_norm = grad_cm * self.c_mass[mask_m]
            step_cm = np.clip(0.03 * innov[mask_m] * gm_norm / (gm_norm * gm_norm + 0.02), -0.04, 0.04)
            self.c_mass[mask_m] = np.clip(
                self.c_mass[mask_m] * (1.0 + step_cm),
                self.c_mass_min[mask_m],
                self.c_mass_max[mask_m],
            )

        # Stage 1d: Damped, strictly bounded dual-timescale disturbance observer
        dq_bias = np.where(in_steady, 0.04 * k_base * innov, 0.0)
        decay_qb = np.where(g2 < 20.0, 0.96, 0.99)
        self.q_bias = np.clip(self.q_bias * decay_qb + dq_bias, -self.q_bias_limit, self.q_bias_limit)
        if np.all(g2 < 20.0):
            self.q_bias = (self.q_bias * 0.90).clip(-0.5 * self.q_bias_limit, 0.5 * self.q_bias_limit)

        same_sign = np.zeros(self.num_zones, dtype=bool)
        if int(_TUNE["fast_bias"]):
            self._consec_active = np.where(active_z & in_steady, self._consec_active + 1, 0)
            same_sign = (self._consec_active >= 2) & ((innov * self._prev_innov) > 0.0) & (np.abs(innov) > 0.03)
            if np.any(same_sign):
                extra_dq = np.where(same_sign, 0.14 * k_base * innov, 0.0)
                self.q_bias = np.clip(self.q_bias + extra_dq, -self.q_bias_limit, self.q_bias_limit)
            self._prev_innov = np.where(active_z, innov, 0.0)

        # Stage 2: Propagate filtered X_{k-1} -> true current state X_k via known action_{k-1}
        h1 = self.hist_km1
        ta_now, tm_now = self._step_2state_implicit(
            ta=self.x_lag_air,
            tm=self.x_lag_mass,
            oat=h1["oat"],
            q_int=h1["q_int"],
            g_air=h1["g_air"],
            t_sup=h1["t_sup"],
            q_rh=h1["q_rh"],
        )
        if int(_TUNE["fast_bias"]) and np.any(same_sign):
            ta_now = ta_now + np.where(same_sign, np.clip(0.35 * innov, -0.40, 0.40), 0.0)
        if int(_TUNE["use_ml_res"]) and "te_est" in h1:
            _, _, k_base_now = self._implicit_coeffs()
            ta_now = ta_now + self._predict_ml_res(
                None, self.x_lag_air, self.x_lag_mass, h1["te_est"], h1["oat"], self.x_lag_air,
                h1["g_air"], h1["q_rh"], k_base_now, h1["is_comf"], h1["hour_f"],
                h1["d_ta_prev"], h1["off_z"], self.err_ema,
            )
        self.t_air_est = ta_now
        self.t_mass_est = tm_now

    def _compute_pump_power(
        self, q_rh: np.ndarray, t_sup: np.ndarray, t_w: np.ndarray | float
    ) -> np.ndarray:
        """Exact water pump electrical power (W) matching pump.py & hot_water_system.py."""
        dt_coil = np.maximum(2.0, t_w - t_sup)
        fw = q_rh / (WATER_RHO_CP * dt_coil)
        tot_q = q_rh.sum(1)
        dp_bar = np.where(
            tot_q > 20.0,
            ((fw.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(0.005, self.dp_max),
            0.0,
        )
        return fw.sum(1) * dp_bar * PASCALS_PER_BAR / PUMP_EFFICIENCY

    def _rollout_pre_ahu_batch(
        self,
        ctrl: dict[str, Any],
        ta_coast_traj: np.ndarray,
        oat_seq: np.ndarray,
        we_seq: np.ndarray,
        wh_seq: np.ndarray,
        tw0: float,
        unocc_steps: int,
        wait_specs: list[tuple[int, bool]],
        c_lo: float,
        c_hi: float,
        pre_margin: np.ndarray,
        ow_base: float,
    ) -> np.ndarray:
        """Vectorized evaluation of exact economic objective J across (W,) wait specs for one AHU."""
        w_cnt = len(wait_specs)
        zi = ctrl["zone_indices"]
        n_z = len(zi)
        if n_z == 0 or w_cnt == 0:
            return np.zeros(w_cnt, dtype=np.float64)

        ta0 = self.t_air_est[zi]
        tm0 = self.t_mass_est[zi]
        ta = np.broadcast_to(ta0, (w_cnt, n_z)).copy()
        tm = np.broadcast_to(tm0, (w_cnt, n_z)).copy()
        tw = np.full(w_cnt, tw0, dtype=np.float64)

        adj_sub_t = ctrl["adj_sub"].T
        ca_dt = self.c_air[zi] / DT_SEC
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        g_m_z = g_m_eff[zi]
        gamma_z = gamma_m[zi]
        k_base_z = k_base[zi]
        inv_k_base_z = 1.0 / k_base_z
        u_ext_z = self.u_ext[zi]
        q_bias_z = self.q_bias[zi]
        area_z = self.zone_area[zi]

        ca_dt_2d = ca_dt[None, :]
        g_m_2d = g_m_z[None, :]
        gamma_2d = gamma_z[None, :]
        one_minus_gamma_2d = 1.0 - gamma_2d
        k_base_2d = k_base_z[None, :]

        cross_mask = np.ones(self.num_zones, dtype=bool)
        cross_mask[zi] = False
        has_cross = bool(cross_mask.any())
        adj_cross = self.adj_g[zi][:, cross_mask] if has_cross else None

        goal_lo = c_lo + pre_margin[zi]
        goal_hi = c_hi - pre_margin[zi]
        goal_lo_2d = goal_lo[None, :]
        goal_hi_2d = goal_hi[None, :]
        ta0_2d = ta0[None, :]
        def_lo_0 = np.maximum(0.0, goal_lo_2d - ta0_2d)
        def_hi_0 = np.maximum(0.0, ta0_2d - goal_hi_2d)
        f_min_200 = VAV_MIN_DAMPER * VAV_MAX_FLOW * math.sqrt(MIN_STATIC_PRESSURE_PA / MAX_STATIC_PRESSURE_PA)
        inv_nz = 1.0 / n_z

        wait_arr = np.array([w for w, _ in wait_specs], dtype=np.int32)
        ramp_arr = np.array([r for _, r in wait_specs], dtype=bool)
        # Exact arrival at s == unocc_steps (step before morning evaluation ends at 06:00)
        rem_ramp_arr = np.maximum(1, (unocc_steps + 1) - wait_arr).astype(np.float64)
        inv_pump_den = 3600.0 / (0.99 * VAV_REHEAT_KV)
        pump_coeff = PASCALS_PER_BAR / PUMP_EFFICIENCY
        inv_f_vav = 1.0 / VAV_MAX_FLOW

        total_j = np.zeros(w_cnt, dtype=np.float64)
        total_steps = unocc_steps + PRE_POST_HORIZON_STEPS
        n_occ_est = max(10, self.est_total_occ)
        q_int_off = area_z * 2.0 + q_bias_z
        q_int_occ = area_z * 10.0 + (1.5 * OCC_SENSIBLE_HEAT_W) + q_bias_z
        len_oat = len(oat_seq) - 1
        len_we = len(we_seq) - 1
        len_wh = len(wh_seq) - 1
        len_ct = len(ta_coast_traj) - 1
        min_wait = int(wait_arr.min())

        for s in range(total_steps):
            oat_s = float(oat_seq[s if s < len_oat else len_oat])
            we_s = float(we_seq[s if s < len_we else len_we])
            wh_s = float(wh_seq[s if s < len_wh else len_wh])
            q_cross = (adj_cross @ ta_coast_traj[s if s < len_ct else len_ct][cross_mask]) if has_cross else 0.0
            is_occ = s >= unocc_steps
            base_env = (u_ext_z * oat_s + q_cross + (q_int_occ if is_occ else q_int_off))[None, :]

            n_vec = ca_dt_2d * ta + g_m_2d * tm + (ta @ adj_sub_t) + base_env
            ta_free = n_vec * inv_k_base_z[None, :]
            tw_avail_s = self.water_max if self.is_ashp else np.minimum(self.water_max, tw + BOILER_HEAT_RATE_K_PER_STEP)

            if s < min_wait:
                ta_next = ta_free
            else:
                if is_occ:
                    t_lo_s = goal_lo_2d
                    t_hi_s = goal_hi_2d
                else:
                    frac = ((s - wait_arr + 1) / rem_ramp_arr).clip(0.0, 1.0)[:, None]
                    use_r = ramp_arr[:, None]
                    t_lo_s = np.where(use_r, ta0_2d + frac * def_lo_0, goal_lo_2d)
                    t_hi_s = np.where(use_r, ta0_2d - frac * def_hi_0, goal_hi_2d)

                need_h = ta_free < t_lo_s
                need_c = ta_free > t_hi_s
                act_z = need_h | need_c
                run_row = (s >= wait_arr) & act_z.any(1)

                if not run_row.any():
                    ta_next = ta_free
                else:
                    n_act_z = np.maximum(1, act_z.sum(1))
                    g_zone_cap = (AIR_RHO_CP * np.minimum(VAV_MAX_FLOW, AHU_MAX_FLOW / n_act_z))[:, None]

                    t_ret = ta.sum(1) * inv_nz
                    t_mix_cap = MAX_RECIRCULATION * t_ret + (1.0 - MAX_RECIRCULATION) * oat_s
                    t_sup_h = np.minimum(self.sup_air_max, t_mix_cap)
                    t_sup_c = np.maximum(self.sup_air_min, np.minimum(t_mix_cap, 286.0))
                    can_econ = (t_ret - oat_s) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
                    r_c = np.where(
                        can_econ & (t_sup_c < t_mix_cap),
                        ((t_sup_c - oat_s) / np.maximum(t_ret - oat_s, 1e-6)).clip(0.0, MAX_RECIRCULATION),
                        MAX_RECIRCULATION,
                    )
                    t_mix_c = r_c * t_ret + (1.0 - r_c) * oat_s

                    dom_cool = need_c.sum(1) > need_h.sum(1)
                    t_sup = np.where(dom_cool, t_sup_c, t_sup_h)[:, None]
                    r_use = np.where(dom_cool, r_c, MAX_RECIRCULATION)
                    t_mix = np.where(dom_cool, t_mix_c, t_mix_cap)

                    t_w_avail = (
                        np.full((w_cnt, 1), self.water_max, dtype=np.float64)
                        if self.is_ashp
                        else tw.clip(self.water_min, self.water_max)[:, None]
                    )
                    q_hyd = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - t_sup)

                    g_c = np.where(
                        need_c & (t_sup < t_hi_s - 0.1),
                        k_base_2d * (ta_free - t_hi_s) / np.maximum(0.15, t_hi_s - t_sup),
                        0.0,
                    )
                    q_h_def = np.maximum(0.0, k_base_2d * (t_lo_s - ta_free))
                    free_h = need_h & (t_sup > t_lo_s + 0.15)
                    g_h_free = np.where(free_h, q_h_def / np.maximum(0.15, t_sup - t_lo_s), 0.0)
                    g_h_coil = np.where(need_h & (~free_h), q_h_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_lo_s), 0.0)
                    g_h_cap = np.maximum(60.0, q_hyd / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup))
                    g_h = np.minimum(g_zone_cap, np.maximum(g_h_free, np.minimum(g_h_coil, g_h_cap)))

                    g_raw = np.where(need_c, np.minimum(g_zone_cap, g_c), g_h)
                    f_raw = g_raw * (1.0 / AIR_RHO_CP)
                    f_max_act = f_raw.max(1)
                    f_min_s = np.maximum(f_min_200, VAV_MIN_DAMPER * np.minimum(VAV_MAX_FLOW, f_max_act))[:, None]
                    f_req = np.maximum(f_min_s, f_raw)
                    f_act = f_req * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_req.sum(1, keepdims=True), 1e-6))
                    g_act = AIR_RHO_CP * f_act
                    f_ahu = f_act.sum(1)

                    q_rh_need = np.maximum(0.0, (k_base_2d + g_act) * t_lo_s - n_vec - g_act * t_sup)
                    q_rh_need = np.where(need_h, q_rh_need, np.where(g_act * t_sup + n_vec < (k_base_2d + g_act) * t_lo_s, q_rh_need, 0.0))
                    q_rh_cap = np.minimum(g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup), q_hyd)
                    q_rh = q_rh_need.clip(0.0, q_rh_cap)

                    ta_act = (n_vec + q_rh + g_act * t_sup) / (k_base_2d + g_act)
                    ta_next = np.where(run_row[:, None], ta_act, ta_free)

                    p_f = (MAX_STATIC_PRESSURE_PA * (f_act.max(1) * inv_f_vav) ** 2).clip(MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA)
                    p_fan = f_ahu * p_f * (2.0 - r_use) / FAN_EFFICIENCY
                    p_chill = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix - t_sup[:, 0]) / COOLING_COP
                    q_gas = q_rh.sum(1)
                    dt_c = np.maximum(2.0, t_w_avail - t_sup)
                    fw = q_rh / (WATER_RHO_CP * dt_c)
                    dp_b = np.where(q_gas > 20.0, ((fw.max(1) * inv_pump_den) ** 2).clip(0.005, self.dp_max), 0.0)
                    p_pump = fw.sum(1) * dp_b * pump_coeff
                    step_eng = we_s * (p_fan + p_chill + p_pump) + wh_s * q_gas
                    total_j += np.where(run_row, step_eng, 0.0)

            tm_next = one_minus_gamma_2d * tm + gamma_2d * ta_next
            if not self.is_ashp:
                tw = tw_avail_s

            if is_occ:
                k_occ = s - unocc_steps
                p_occ = 1.0 - (1.0 - OCC_ARRIVAL_PROB_PER_STEP) ** (n_occ_est * (k_occ + 1))
                dev = np.maximum(0.0, np.maximum(c_lo - ta_next, ta_next - c_hi))
                reg_2d = dev * 0.2 if dev.max() <= 5.0 else np.where(dev <= 5.0, dev * 0.2, 1.0 + ((dev - 5.0) * 0.2) ** 2)
                total_j += (p_occ * ow_base) * reg_2d.sum(1)

            ta = ta_next
            tm = tm_next

        oat_end = float(oat_seq[-1])
        we_end = float(we_seq[-1])
        eta_air = ca_dt / k_base_z
        cm_dt = self.c_mass[zi] / DT_SEC
        frac_keep = self.g_am[zi] / np.maximum(self.g_am[zi] + u_ext_z, 1.0)
        eta_mass = frac_keep * eta_air
        if oat_end > c_hi:
            d_ta_c = np.maximum(0.0, ta0_2d - np.maximum(ta, c_lo))
            d_tm_c = np.maximum(0.0, tm0[None, :] - np.maximum(tm, c_lo))
            total_j -= (we_end / COOLING_COP) * ((eta_air * ca_dt)[None, :] * d_ta_c + (eta_mass * cm_dt)[None, :] * d_tm_c).sum(1)

        dev_end = np.maximum(0.0, np.maximum(c_lo - ta, ta - c_hi))
        if dev_end.max() > 1e-4:
            n_rec = np.minimum(48.0, dev_end / 0.15)
            reg_end = dev_end * 0.2 if dev_end.max() <= 5.0 else np.where(dev_end <= 5.0, dev_end * 0.2, 1.0 + ((dev_end - 5.0) * 0.2) ** 2)
            total_j += ow_base * (0.5 * n_rec * reg_end).sum(1)

        return total_j

    def _rollout_pre_ahu_branch(
        self,
        ctrl: dict[str, Any],
        ta_coast_traj: np.ndarray,
        oat_seq: np.ndarray,
        we_seq: np.ndarray,
        wh_seq: np.ndarray,
        tw0: float,
        unocc_steps: int,
        wait_steps: int,
        c_lo: float,
        c_hi: float,
        pre_margin: np.ndarray,
        ow_base: float,
        use_ramp: bool = True,
    ) -> float:
        """Evaluate exact economic objective J for one AHU from now through 06:00 + 90 min."""
        return float(
            self._rollout_pre_ahu_batch(
                ctrl, ta_coast_traj, oat_seq, we_seq, wh_seq,
                tw0, unocc_steps, [(wait_steps, use_ramp)],
                c_lo, c_hi, pre_margin, ow_base,
            )[0]
        )

    @staticmethod
    def _norm_ppf(p_upper: np.ndarray) -> np.ndarray:
        """Fast normal inverse CDF z = Phi^{-1}(p_upper) for p_upper in [0.54, 0.98]."""
        rho = np.clip(1.0 - p_upper, 0.01, 0.48)
        t = np.sqrt(-2.0 * np.log(rho))
        num = 2.515517 + 0.802853 * t + 0.010328 * t * t
        den = 1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t
        return np.maximum(0.05, t - num / den)

    def _compute_step_context(
        self,
        obs: np.ndarray,
        oat_k: float,
        water_temp_now: float,
        hour_f: float,
        day_i: int,
        comfort_now: bool,
        comfort_soon: bool,
        has_people: bool,
        w_elec: float,
        w_heat: float,
    ) -> dict[str, Any]:
        dt_h = DT_SEC / 3600.0
        step_tol = dt_h + 1e-4
        h_end = (hour_f + dt_h) % 24.0
        d_end = (day_i + (1 if hour_f + dt_h >= 24.0 else 0)) % 7
        is_weekday_now = day_i < 5
        is_weekday_end = d_end < 5

        near_morning_edge = (self.morning_start_hour - step_tol) <= hour_f < self.morning_start_hour
        near_evening_edge = (self.evening_start_hour - step_tol) <= hour_f < self.evening_start_hour

        if near_morning_edge:
            comfort_end = comfort_soon if self.comfort_soon_idx is not None else is_weekday_end
        elif near_evening_edge:
            comfort_end = False
        elif self.comfort_now_idx is not None:
            comfort_end = comfort_now
        else:
            comfort_end = is_weekday_end and (self.morning_start_hour <= h_end < self.evening_start_hour)

        p_hol_now = 0.0
        if int(_TUNE["ood_v9"]):
            if comfort_now and (not self.workday_seen_occ):
                pi_hol = 0.0385
                n_occ_eff = max(8, self.est_total_occ)
                m_trials = max(0, self.workday_zero_occ_steps - 1)
                if m_trials >= 1:
                    lik_work = (1.0 - OCC_ARRIVAL_PROB_PER_STEP) ** (m_trials * n_occ_eff)
                    p_hol_now = pi_hol / max(pi_hol + (1.0 - pi_hol) * lik_work, 1e-12)
                empty_holiday = (
                    (m_trials >= 2)
                    and (p_hol_now >= 0.92)
                    and (hour_f >= self.morning_start_hour + 0.16)
                )
            else:
                empty_holiday = False
        else:
            empty_holiday = (
                comfort_now
                and (not self.workday_seen_occ)
                and (
                    self.workday_zero_occ_steps
                    >= (3 if (self.est_total_occ >= 45 and int(_TUNE["hol_steps"]) == 4) else int(_TUNE["hol_steps"]))
                )
                and (hour_f >= self.morning_start_hour + 0.25)
            )
        seen_occ_ever = self.seen_noncomfort or (self.max_occ_obs > self.min_occ_obs + 1e-4)
        early_departed = (
            comfort_now
            and seen_occ_ever
            and self.workday_seen_occ
            and (not has_people)
            and (hour_f >= 13.0)
        )

        mins_to_morning = (self.morning_start_hour - hour_f) * 60.0
        if -60.0 < mins_to_morning < 0.0:
            mins_to_morning = 0.0
        c_lo_w, _ = self.comfort_window
        cold_z = np.maximum(0.0, c_lo_w - self.t_air_est)
        cold_def = float(cold_z.max())
        dyn_w = (
            min(150.0, max(75.0, math.ceil(cold_def / 0.85) * 5.0 + 15.0))
            if (is_weekday_now and cold_def > 5.0)
            else PRE_MAX_WINDOW_MIN
        )
        cold_ext = is_weekday_now and ((mins_to_morning <= 60.0 and comfort_soon) or cold_def > 12.0)
        eff_max_win = max(120.0, dyn_w) if cold_ext else PRE_MAX_WINDOW_MIN
        eff_boiler_win = (dyn_w + 45.0) if cold_ext else PRE_BOILER_WINDOW_MIN

        respect_soon = (self.comfort_soon_idx is None) or (mins_to_morning > 60.0) or comfort_soon
        if not int(_TUNE["ood_v9"]):
            respect_soon = respect_soon or (cold_def > 12.0)

        in_pre_morning_window = (
            (not comfort_end)
            and is_weekday_now
            and (0.0 < mins_to_morning <= eff_boiler_win)
            and respect_soon
        )
        oat_day_max = (
            float(max(self.oat_hist_24h)) if len(self.oat_hist_24h) >= 48 else (oat_k + 6.0)
        )
        if (
            int(_TUNE["use_ml_oat"])
            and int(_TUNE["use_ml_oat12_daymax"])
            and len(self.oat_hist_24h) >= 289
        ):
            oat_fc12 = self._forecast_oat_seq(oat_k, 144, max_delta=12.0)
            if len(oat_fc12) > 0:
                oat_day_max = max(oat_k, 0.5 * oat_day_max + 0.5 * float(np.max(oat_fc12)))
        is_cold_all_day = oat_day_max < (c_lo_w - 4.0)

        def_lo, def_hi = self.comfort_window if comfort_end else self.eco_window
        band_lo, band_hi = self._read_custom_zone_bands(obs, def_lo, def_hi, comfort_end)

        thaw_on = bool(int(_TUNE["thaw_v9"]))
        thaw_win = float(_TUNE["thaw_win"])
        thaw_tau = float(_TUNE["thaw_tau"])
        thaw_zone = float(_TUNE["thaw_zone"])
        blr_early = False
        is_pre_mon_eve = (day_i == 6) and (hour_f >= 22.0)

        if (
            thaw_on
            and (not comfort_end)
            and (is_weekday_now or is_pre_mon_eve)
            and (not empty_holiday)
            and (not early_departed)
            and (cold_def > 12.0)
        ):
            if is_weekday_now and hour_f < self.morning_start_hour:
                mins_to_thaw_m = (self.morning_start_hour - hour_f) * 60.0
            elif is_pre_mon_eve:
                mins_to_thaw_m = (24.0 - hour_f + self.morning_start_hour) * 60.0
            else:
                mins_to_thaw_m = 9999.0

            soon_ok_thaw = (not int(_TUNE["ood_v9"])) or (self.comfort_soon_idx is None) or (mins_to_thaw_m > 60.0) or comfort_soon
            if soon_ok_thaw and 0.0 < mins_to_thaw_m <= thaw_win + 80.0:
                e_air_z = self.c_air * cold_z
                e_mass_z = self.c_mass * np.maximum(0.0, (c_lo_w - 1.5) - self.t_mass_est)
                e_need_z = e_air_z + 0.85 * e_mass_z
                t_mix_ref = MAX_RECIRCULATION * 290.0 + (1.0 - MAX_RECIRCULATION) * oat_k
                t_mid_z = 0.5 * (np.minimum(self.t_air_est, c_lo_w) + c_lo_w)
                q_hyd_max = HYDRAULIC_CAP_COEFF * max(10.0, self.water_max - t_mix_ref)
                q_air_max = AIR_RHO_CP * VAV_MAX_FLOW * np.maximum(2.0, VAV_MAX_DISCHARGE_K - t_mid_z)
                q_coil_net = np.minimum(
                    q_hyd_max * np.maximum(0.15, (VAV_MAX_DISCHARGE_K - t_mid_z) / max(1.0, VAV_MAX_DISCHARGE_K - t_mix_ref)),
                    q_air_max,
                )
                q_net_z = np.maximum(2500.0, 0.85 * q_coil_net - self.u_ext * np.maximum(0.0, t_mid_z - oat_k))
                tau_rec_min = (e_need_z / q_net_z) / 60.0
                max_tau_rec = float(tau_rec_min.max())

                blr_early = bool((not self.is_ashp) and (cold_def > 16.0) and (max_tau_rec > thaw_tau))

                if (
                    (cold_def > 16.0)
                    and (150.0 < mins_to_thaw_m <= thaw_win)
                    and (not int(_TUNE["preheat_gate_530"]) or mins_to_thaw_m <= 30.0)
                ):
                    ahu_modes_th: list[str] = []
                    miss_h_th = np.zeros(self.num_zones, dtype=bool)
                    for ctrl in self.ahu_controllers:
                        zi = ctrl["zone_indices"]
                        if len(zi) > 0:
                            ahu_tau = float(tau_rec_min[zi].max())
                            ahu_cmax = float(cold_z[zi].max())
                            if (ahu_tau > thaw_tau) and (ahu_cmax > 16.0) and (ahu_tau >= 0.65 * mins_to_thaw_m):
                                ahu_modes_th.append("PRE_ACTIVE")
                                miss_h_th[zi] = (tau_rec_min[zi] > 150.0) & (cold_z[zi] > thaw_zone)
                            else:
                                ahu_modes_th.append("PRE_WAIT")
                        else:
                            ahu_modes_th.append("PRE_WAIT")

                    if any(am == "PRE_ACTIVE" for am in ahu_modes_th) and bool(miss_h_th.any()):
                        steps_to_6am = max(1, int(math.ceil(mins_to_thaw_m / 5.0)))
                        ow_base = 0.6 / max(1, self.num_zones)
                        eco_lo = float(self.eco_window[0])
                        t_th = np.where(miss_h_th, c_lo_w, eco_lo)
                        oat_th = self._forecast_oat_seq(oat_k, 1, max_delta=4.0)
                        we_th, wh_th = self._future_tariff_seq(hour_f, day_i, oat_th)
                        return {
                            "mode": "PRE_ACTIVE",
                            "ahu_modes": ahu_modes_th,
                            "comfort_end": False,
                            "band_lo": t_th,
                            "band_hi": band_hi,
                            "occ_weight": np.where(miss_h_th, ow_base * 6.0, 0.0),
                            "target_lo": t_th,
                            "target_hi": band_hi,
                            "need_boiler_prewarm": blr_early,
                            "prewarm_water_sp": self.water_max if blr_early else self.water_min,
                            "rem_occ_steps": steps_to_6am,
                            "rem_day_heat_steps": steps_to_6am + 156,
                            "horizon_steps": 2,
                            "oat_k": oat_k,
                            "hour_f": hour_f,
                            "day_i": day_i,
                            "w_elec": w_elec,
                            "w_heat": w_heat,
                            "oat_day_max": oat_day_max,
                            "is_cold_all_day": is_cold_all_day,
                            "oat_seq": oat_th,
                            "we_seq": we_th,
                            "wh_seq": wh_th,
                            "low_p_cap": float(_TUNE["thaw_p"]),
                        }

        if (not comfort_end and not in_pre_morning_window) or empty_holiday or early_departed:
            return {
                "mode": "IDLE",
                "ahu_modes": ["IDLE"] * self.num_ahus,
                "comfort_end": False,
                "band_lo": band_lo,
                "band_hi": band_hi,
                "occ_weight": np.zeros(self.num_zones, dtype=np.float64),
                "target_lo": band_lo,
                "target_hi": band_hi,
                "need_boiler_prewarm": blr_early,
                "prewarm_water_sp": self.water_max if blr_early else self.water_min,
                "rem_occ_steps": 0,
                "rem_day_heat_steps": 0,
                "horizon_steps": 1,
                "oat_k": oat_k,
                "hour_f": hour_f,
                "day_i": day_i,
                "w_elec": w_elec,
                "w_heat": w_heat,
                "oat_day_max": oat_day_max,
                "is_cold_all_day": is_cold_all_day,
            }

        if in_pre_morning_window:
            steps_to_6am = max(1, int(math.ceil(mins_to_morning / 5.0)))
            unocc_steps = max(0, steps_to_6am - (0 if int(_TUNE["preheat_delay"]) else 2))
            unocc_cold = max(0, steps_to_6am - 1)
            coast_steps = steps_to_6am
            day_occ_steps = max(1, int(round((self.evening_start_hour - self.morning_start_hour) * 12.0)))
            rem_day_heat_steps = unocc_steps + day_occ_steps
            c_lo, c_hi = self.comfort_window
            pre_margin = np.clip(1.25 * self.err_ema, 0.08, float(_TUNE["margin_max"]))

            n_pre_tot = max(unocc_steps, unocc_cold) + PRE_POST_HORIZON_STEPS
            oat_pre_seq = self._forecast_oat_seq(oat_k, n_pre_tot, max_delta=8.0)
            we_pre_seq, wh_pre_seq = self._future_tariff_seq(hour_f, day_i, oat_pre_seq)

            ta_coast_traj = np.empty((coast_steps + 1, self.num_zones), dtype=np.float64)
            ta_c = self.t_air_est.copy()
            tm_c = self.t_mass_est.copy()
            ta_coast_traj[0] = ta_c
            q_int_off = self.zone_area * 2.0
            zeros_z = np.zeros(self.num_zones, dtype=np.float64)
            for s in range(coast_steps):
                ta_c, tm_c = self._step_2state_implicit(
                    ta_c, tm_c, float(oat_pre_seq[min(s, len(oat_pre_seq) - 1)]), q_int_off, zeros_z, ta_c, zeros_z
                )
                ta_coast_traj[s + 1] = ta_c

            heat_mask = ta_c < (c_lo + pre_margin)
            cool_mask = ta_c > (c_hi - pre_margin)
            need_heat = bool(heat_mask.any())

            g_m_eff, gamma_m_all, k_base = self._implicit_coeffs()
            def_k = np.maximum(0.0, (c_lo + pre_margin) - ta_c)
            t_mix_6 = MAX_RECIRCULATION * c_lo + (1.0 - MAX_RECIRCULATION) * float(oat_pre_seq[min(coast_steps - 1, len(oat_pre_seq) - 1)])
            t_sup_6 = min(self.sup_air_max, t_mix_6)
            q_6am = np.where(heat_mask, k_base * def_k, 0.0)
            tw_6_zones = t_sup_6 + q_6am / (0.90 * HYDRAULIC_CAP_COEFF)
            target_tw_6am = float(
                np.clip(
                    float(tw_6_zones.max()) if need_heat else self.water_min,
                    self.water_min,
                    self.water_max,
                )
            )
            steps_boiler_warm = (
                0.0
                if (self.is_ashp or not need_heat)
                else max(0.0, (target_tw_6am - water_temp_now) / BOILER_HEAT_RATE_K_PER_STEP)
            )

            ow_base = 0.6 / max(1, self.num_zones)
            ahu_modes: list[str] = []
            miss_h = np.zeros(self.num_zones, dtype=bool)
            miss_c = np.zeros(self.num_zones, dtype=bool)
            goal_lo = c_lo + pre_margin
            goal_hi = c_hi - pre_margin
            pre_t_lo = goal_lo.copy()
            pre_t_hi = goal_hi.copy()

            we_peak_13, _ = self._energy_weights(13.0, True, oat_k)
            ca_dt = self.c_air / DT_SEC
            cm_dt = self.c_mass / DT_SEC
            eta_air = ca_dt / k_base
            frac_keep = self.g_am / np.maximum(self.g_am + self.u_ext, 1.0)
            use_cold_mw = cold_ext and (
                (mins_to_morning <= 60.0 and comfort_soon)
                or (cold_def > 12.0 and mins_to_morning <= dyn_w)
            )

            for ctrl in self.ahu_controllers:
                zi = ctrl["zone_indices"]
                if len(zi) == 0:
                    ahu_modes.append("PRE_WAIT")
                    continue

                ahu_m = "PRE_WAIT"
                ahu_has_heat = bool(heat_mask[zi].any())
                if (
                    (mins_to_morning <= eff_max_win)
                    and (ahu_has_heat or cool_mask[zi].any())
                    and (not int(_TUNE["preheat_gate_530"]) or mins_to_morning <= 30.0)
                ):
                    if ahu_has_heat:
                        if use_cold_mw:
                            w_cands = [w for w in (1, 2, 3, 5, 8) if w <= unocc_cold]
                            if not w_cands:
                                w_cands = [1]
                            specs = [(0, True), (0, False)] + [(w, False) for w in w_cands]
                            jv = self._rollout_pre_ahu_batch(
                                ctrl, ta_coast_traj, oat_pre_seq, we_pre_seq, wh_pre_seq,
                                water_temp_now, unocc_cold, specs, c_lo, c_hi, pre_margin, ow_base,
                            )
                            j_start = float(min(jv[0], jv[1]))
                            j_wait = float(jv[2:].min())
                            ahu_cold = float(np.maximum(0.0, c_lo - self.t_air_est[zi]).max())
                            pick_full = (steps_to_6am <= 1) or ((ahu_cold > 12.5) and (jv[1] <= jv[0]))
                            force_cold = (not int(_TUNE["preheat_delay"])) and (cold_def > 7.0) and (
                                steps_to_6am <= max(6, int(math.ceil(cold_def * 0.90)))
                            )
                            should_start = (j_start <= j_wait) or force_cold
                        else:
                            if unocc_steps > 0:
                                specs = [(0, False), (1, False), (0, True), (1, True)]
                                jv = self._rollout_pre_ahu_batch(
                                    ctrl, ta_coast_traj, oat_pre_seq, we_pre_seq, wh_pre_seq,
                                    water_temp_now, unocc_steps, specs, c_lo, c_hi, pre_margin, ow_base,
                                )
                                j_start = float(min(jv[0], jv[2]))
                                j_wait = float(min(jv[1], jv[3]))
                                pick_full = jv[0] <= jv[2]
                            else:
                                jv = self._rollout_pre_ahu_batch(
                                    ctrl, ta_coast_traj, oat_pre_seq, we_pre_seq, wh_pre_seq,
                                    water_temp_now, unocc_steps, [(0, False), (1, False)],
                                    c_lo, c_hi, pre_margin, ow_base,
                                )
                                j_start = float(jv[0])
                                j_wait = float(jv[1])
                                pick_full = False
                            should_start = j_start < j_wait
                    else:
                        jv = self._rollout_pre_ahu_batch(
                            ctrl, ta_coast_traj, oat_pre_seq, we_pre_seq, wh_pre_seq,
                            water_temp_now, unocc_steps, [(0, False), (1, False)],
                            c_lo, c_hi, pre_margin, ow_base,
                        )
                        pick_full = False
                        should_start = jv[0] < jv[1]

                    if should_start:
                        ahu_m = "PRE_ACTIVE"
                        miss_h[zi] = heat_mask[zi]
                        miss_c[zi] = cool_mask[zi]
                        if pick_full:
                            pre_t_lo[zi] = goal_lo[zi]
                            pre_t_hi[zi] = goal_hi[zi]
                        else:
                            frac = 1.0 if (steps_to_6am <= 1 and ahu_has_heat) else min(1.0, 1.0 / max(1, steps_to_6am))
                            pre_t_lo[zi] = self.t_air_est[zi] + frac * np.maximum(0.0, goal_lo[zi] - self.t_air_est[zi])
                            pre_t_hi[zi] = self.t_air_est[zi] - frac * np.maximum(0.0, self.t_air_est[zi] - goal_hi[zi])
                        if ahu_has_heat and steps_to_6am == 1:
                            pre_t_lo[zi] = np.maximum(pre_t_lo[zi], goal_lo[zi])

                if ahu_m == "PRE_WAIT" and (not need_heat) and oat_k < float(self.t_air_est[zi].mean()) - 1.5:
                    ta_z = self.t_air_est[zi]
                    tm_z = self.t_mass_est[zi]
                    fmax_nf = VAV_MAX_FLOW * math.sqrt(MIN_STATIC_PRESSURE_PA / MAX_STATIC_PRESSURE_PA)
                    t_floor = np.maximum(c_lo + pre_margin[zi], oat_k + 0.5)
                    warm_z = ta_z > t_floor + 0.15
                    if warm_z.any():
                        g_want = np.where(
                            warm_z,
                            ca_dt[zi] * np.maximum(0.0, ta_z - t_floor) / np.maximum(1.2, ta_z - oat_k),
                            0.0,
                        )
                        d_nf = ((g_want / AIR_RHO_CP) / max(fmax_nf, 1e-4)).clip(VAV_MIN_DAMPER, 0.85)
                        f_unr = d_nf * fmax_nf
                        f_act = f_unr * min(1.0, AHU_MAX_FLOW / max(float(f_unr.sum()), 1e-6))
                        g_act = AIR_RHO_CP * f_act
                        q_inter_z = self.adj_g[zi] @ self.t_air_est
                        n_vec = ca_dt[zi] * ta_z + g_m_eff[zi] * tm_z + self.u_ext[zi] * oat_k + q_inter_z + q_int_off[zi] + self.q_bias[zi]
                        ta_fl = (n_vec + g_act * oat_k) / (k_base[zi] + g_act)
                        tm_fl = (1.0 - gamma_m_all[zi]) * tm_z + gamma_m_all[zi] * ta_fl
                        ta_no = n_vec / k_base[zi]
                        tm_no = (1.0 - gamma_m_all[zi]) * tm_z + gamma_m_all[zi] * ta_no

                        d_ta = np.maximum(0.0, ta_no - ta_fl)
                        d_tm = np.maximum(0.0, tm_no - tm_fl)
                        dq_stored = float((
                            ca_dt[zi] * d_ta * eta_air[zi]
                            + cm_dt[zi] * d_tm * frac_keep[zi] * eta_air[zi]
                        ).sum())
                        val_saved = (we_peak_13 / COOLING_COP) * dq_stored
                        fan_cost = w_elec * float(f_act.sum()) * MIN_STATIC_PRESSURE_PA * 2.0 / FAN_EFFICIENCY
                        if val_saved > fan_cost and np.all(ta_fl >= c_lo + pre_margin[zi]):
                            ahu_m = "NIGHT_FLUSH"

                ahu_modes.append(ahu_m)

            active_pre = miss_h | miss_c
            any_pre_active = any(m == "PRE_ACTIVE" for m in ahu_modes)
            any_flush = any(m == "NIGHT_FLUSH" for m in ahu_modes)

            need_boiler_prewarm = (need_heat and (not self.is_ashp) and (
                any_pre_active or (steps_to_6am <= int(math.ceil(steps_boiler_warm)) + 2)
            )) or blr_early
            pre_tw_sp = self.water_max if blr_early else (target_tw_6am if need_boiler_prewarm else self.water_min)

            occ_w = np.where(active_pre, ow_base * (2.2 if steps_to_6am <= 2 else (1.5 if steps_to_6am <= 5 else 1.2)), 0.0)
            pre_h_steps = min(3, steps_to_6am) if any_pre_active else 1
            pre_h_roll = max(0, pre_h_steps - 1)
            oat_pre_c = oat_pre_seq[:pre_h_roll] if len(oat_pre_seq) >= pre_h_roll else self._forecast_oat_seq(oat_k, pre_h_roll, max_delta=4.0)
            we_pre_c, wh_pre_c = (we_pre_seq[:pre_h_roll], wh_pre_seq[:pre_h_roll]) if len(we_pre_seq) >= pre_h_roll else self._future_tariff_seq(hour_f, day_i, oat_pre_c)

            top_mode = "PRE_ACTIVE" if any_pre_active else ("NIGHT_FLUSH" if any_flush else "PRE_WAIT")
            return {
                "mode": top_mode,
                "ahu_modes": ahu_modes,
                "comfort_end": False,
                "band_lo": np.where(miss_h, pre_t_lo, band_lo),
                "band_hi": np.where(miss_c, pre_t_hi, band_hi),
                "occ_weight": occ_w,
                "target_lo": np.where(miss_h, pre_t_lo, np.where(any_flush, goal_lo, band_lo)),
                "target_hi": np.where(miss_c, pre_t_hi, band_hi),
                "need_boiler_prewarm": need_boiler_prewarm,
                "prewarm_water_sp": pre_tw_sp,
                "rem_occ_steps": steps_to_6am if any_pre_active else 0,
                "rem_day_heat_steps": rem_day_heat_steps,
                "horizon_steps": pre_h_steps,
                "oat_k": oat_k,
                "hour_f": hour_f,
                "day_i": day_i,
                "w_elec": w_elec,
                "w_heat": w_heat,
                "oat_day_max": oat_day_max,
                "is_cold_all_day": is_cold_all_day,
                "oat_seq": oat_pre_c,
                "we_seq": we_pre_c,
                "wh_seq": wh_pre_c,
            }

        # Occupied COMFORT period: Chance-Constrained Newsvendor Adaptive Safety Margin
        mins_to_evening = max(0.0, (self.evening_start_hour - (hour_f + dt_h)) * 60.0)
        if int(_TUNE["ctrl_v9"]):
            rem_occ_steps = max(1, int(round(mins_to_evening / 5.0)))
        else:
            rem_occ_steps = max(1, int(math.floor(mins_to_evening / 5.0)) + 1)

        lam_c = 0.12 / max(1, self.num_zones)
        ca_dt = self.c_air / DT_SEC
        g_eff_term = self.u_ext + 0.12 * self.g_am + 0.15 * ca_dt
        if oat_k < np.mean(band_lo):
            c_e_z = w_heat * g_eff_term * (1.0 + 0.04 * np.maximum(0.0, band_lo - oat_k))
        elif oat_k > np.mean(band_hi):
            c_e_z = (w_elec / COOLING_COP) * g_eff_term * (1.0 + 0.04 * np.maximum(0.0, oat_k - band_hi))
        else:
            c_e_z = np.minimum(w_heat, w_elec / COOLING_COP) * 0.4 * g_eff_term

        rho = np.clip(c_e_z / max(lam_c, 1e-6), 0.02, 0.46)
        z_q = np.clip(self._norm_ppf(1.0 - rho), 0.15, 1.80)
        margin = np.clip(z_q * self.err_ema, float(_TUNE["margin_min"]), float(_TUNE["margin_max"]))

        if rem_occ_steps <= 4:
            taper = max(0.20, float(rem_occ_steps) / 4.0)
            margin = np.minimum(margin * taper, 0.06 if rem_occ_steps > 2 else 0.02)
            margin = np.maximum(margin, float(_TUNE["margin_min"]))

        target_lo = band_lo + margin
        target_hi = band_hi - margin
        if (not int(_TUNE["no_mfloor"])) and oat_k < float(band_lo.mean()) - 2.0:
            m_floor = (
                np.clip(1.30 * self.err_ema, 0.085, 0.28)
                if is_cold_all_day
                else np.clip(1.15 * self.err_ema, 0.055, 0.28)
            )
            target_lo = np.minimum(band_hi - 0.10, np.maximum(target_lo, band_lo + m_floor))

        w_occ = 0.6 / max(1, self.num_zones)
        if int(_TUNE["ood_v9"]) and (not self.workday_seen_occ) and p_hol_now > 0.0:
            w_occ *= max(0.15, 1.0 - 0.85 * p_hol_now)
        occ_weight = np.full(self.num_zones, w_occ, dtype=np.float64)
        if (
            int(_TUNE["occupancy_prob"])
            and not has_people
            and not self.workday_seen_occ
            and self.workday_zero_occ_steps <= 2
            and hour_f < self.morning_start_hour + 0.25
        ):
            # Each estimated occupant independently transitions from away to work
            # with the simulator's measured per-step arrival probability.
            p_any = 1.0 - (1.0 - OCC_ARRIVAL_PROB_PER_STEP) ** max(1, self.est_total_occ)
            occ_weight *= float(np.clip(p_any, 0.0, 1.0))
        h_steps = min(int(_TUNE["horizon"]), rem_occ_steps)
        if int(_TUNE["occupancy_zero"]) and not has_people and not self.workday_seen_occ:
            # No comfort regret is charged at this step when the occupancy observation is zero.
            occ_weight.fill(0.0)
        h_roll = max(0, h_steps - 1)
        oat_seq = self._forecast_oat_seq(oat_k, h_roll, max_delta=4.0)
        we_seq, wh_seq = self._future_tariff_seq(hour_f, day_i, oat_seq)

        return {
            "mode": "COMFORT",
            "ahu_modes": ["COMFORT"] * self.num_ahus,
            "comfort_end": True,
            "band_lo": band_lo,
            "band_hi": band_hi,
            "occ_weight": occ_weight,
            "target_lo": target_lo,
            "target_hi": target_hi,
            "need_boiler_prewarm": False,
            "prewarm_water_sp": self.water_min,
            "rem_occ_steps": rem_occ_steps,
            "rem_day_heat_steps": rem_occ_steps,
            "horizon_steps": h_steps,
            "oat_k": oat_k,
            "hour_f": hour_f,
            "day_i": day_i,
            "w_elec": w_elec,
            "w_heat": w_heat,
            "oat_day_max": oat_day_max,
            "is_cold_all_day": is_cold_all_day,
            "oat_seq": oat_seq,
            "we_seq": we_seq,
            "wh_seq": wh_seq,
        }

    @staticmethod
    def _comfort_regret(temp: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        dev = np.maximum(0.0, np.maximum(lo - temp, temp - hi))
        lin = dev / 5.0
        quad = 1.0 + ((dev - 5.0) / 5.0) ** 2
        return np.where(dev <= 5.0, lin, quad)

    def _rollout_future_closed_loop(
        self,
        ta_start: np.ndarray,
        tm_start: np.ndarray,
        n_roll: int,
        oat_seq: np.ndarray,
        we_seq: np.ndarray,
        wh_seq: np.ndarray,
        water_temp_now: float,
        t_ret_est: float,
        ca_dt: np.ndarray,
        cm_dt_z: np.ndarray,
        tm_ref_z: np.ndarray,
        g_am_z: np.ndarray,
        g_m_eff_z: np.ndarray,
        gamma_m_z: np.ndarray,
        k_base_z: np.ndarray,
        u_ext_z: np.ndarray,
        adj_sub: np.ndarray,
        q_inter_ext_z: np.ndarray,
        q_int_z: np.ndarray,
        q_bias_z: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        t_lo: np.ndarray,
        t_hi: np.ndarray,
        ow: np.ndarray,
        rem_occ_steps: int,
        is_comfort: bool,
        is_cold_all_day: bool = True,
        oat_day_max: float = 290.0,
        te_z: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized time-varying H-step closed-loop rollout over M candidates (shape (M, Z))."""
        m_cnt = ta_start.shape[0]
        if n_roll <= 0:
            return np.zeros(m_cnt, dtype=np.float64), np.full(m_cnt, self.water_min, dtype=np.float64)

        ta = ta_start.copy()
        tm = tm_start.copy()
        total_fut = np.zeros(m_cnt, dtype=np.float64)
        tw_peak = np.full(m_cnt, self.water_min, dtype=np.float64)

        t_w_f = np.full(
            m_cnt,
            self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max)),
            dtype=np.float64,
        )

        n_z = max(1, ta.shape[1])
        inv_nz = 1.0 / n_z
        f_zone_cap = min(VAV_MAX_FLOW, AHU_MAX_FLOW / max(1.0, 0.45 * n_z))
        g_zone_cap = AIR_RHO_CP * f_zone_cap
        f_min_200 = VAV_MIN_DAMPER * VAV_MAX_FLOW * math.sqrt(MIN_STATIC_PRESSURE_PA / MAX_STATIC_PRESSURE_PA)

        ca_dt_2d = ca_dt[None, :]
        g_m_2d = g_m_eff_z[None, :]
        gamma_2d = gamma_m_z[None, :]
        one_minus_gamma_2d = 1.0 - gamma_2d
        k_base_2d = k_base_z[None, :]
        inv_k_base_2d = 1.0 / k_base_2d
        u_ext_2d = u_ext_z[None, :]
        q_fix_2d = (q_inter_ext_z + q_int_z + q_bias_z)[None, :]
        lo_2d = lo[None, :]
        hi_2d = hi[None, :]
        t_lo_2d = t_lo[None, :]
        t_hi_2d = t_hi[None, :]
        ow_2d = ow[None, :]
        adj_sub_t = adj_sub.T
        inv_pump_den = 3600.0 / (0.99 * VAV_REHEAT_KV)
        pump_coeff = PASCALS_PER_BAR / PUMP_EFFICIENCY
        inv_f_vav = 1.0 / VAV_MAX_FLOW
        tw_cap_div = 1.0 / max(HYDRAULIC_CAP_COEFF * 0.90, 1.0)

        for _step in range(n_roll):
            oat_s = float(oat_seq[_step])
            we_s = float(we_seq[_step])
            wh_s = float(wh_seq[_step])

            t_ret_row = (ta.sum(1) * inv_nz).clip(float(ta.min()) - 0.5, float(ta.max()) + 0.5)
            t_mix_cap_f = MAX_RECIRCULATION * t_ret_row + (1.0 - MAX_RECIRCULATION) * oat_s
            can_econ_f = (t_ret_row - oat_s) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
            t_sup_cool_f = np.maximum(self.sup_air_min, np.minimum(t_mix_cap_f, 286.0))
            r_cool_f = np.where(
                can_econ_f & (t_sup_cool_f < t_mix_cap_f),
                ((t_sup_cool_f - oat_s) / np.maximum(t_ret_row - oat_s, 1e-6)).clip(0.0, MAX_RECIRCULATION),
                MAX_RECIRCULATION,
            )
            t_mix_cool_f = r_cool_f * t_ret_row + (1.0 - r_cool_f) * oat_s
            t_sup_heat_f = np.minimum(self.sup_air_max, t_mix_cap_f)
            env_const = u_ext_2d * oat_s + (ta @ adj_sub_t) + q_fix_2d

            q_hyd_f = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_f - t_sup_heat_f)[:, None]
            ta_f = (ca_dt_2d * ta + g_m_2d * tm + env_const) * inv_k_base_2d
            need_h = ta_f < t_lo_2d
            need_c = ta_f > t_hi_2d
            any_act = (need_h | need_c).any(1, keepdims=True)

            g_c = np.where(
                need_c & (t_sup_cool_f[:, None] < t_hi_2d - 0.1),
                k_base_2d * (ta_f - t_hi_2d) / np.maximum(0.15, t_hi_2d - t_sup_cool_f[:, None]),
                0.0,
            )
            q_h_def = np.maximum(0.0, k_base_2d * (t_lo_2d - ta_f))
            free_h = need_h & (t_sup_heat_f[:, None] > t_lo_2d + 0.15)
            g_h_free = np.where(free_h, q_h_def / np.maximum(0.15, t_sup_heat_f[:, None] - t_lo_2d), 0.0)
            g_h_coil = np.where(need_h & (~free_h), q_h_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_lo_2d), 0.0)
            g_h_cap = np.maximum(60.0, q_hyd_f / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_heat_f[:, None]))
            g_h = np.minimum(g_zone_cap, np.maximum(g_h_free, np.minimum(g_h_coil, g_h_cap)))

            g_act_raw = np.where(need_c, np.minimum(g_zone_cap, g_c), g_h)
            f_act_raw = g_act_raw * (1.0 / AIR_RHO_CP)
            f_max_active = f_act_raw.max(1, keepdims=True)
            f_min_step = np.maximum(f_min_200, VAV_MIN_DAMPER * np.minimum(VAV_MAX_FLOW, f_max_active))
            f_req = np.where(any_act, np.maximum(f_min_step, f_act_raw), 0.0)
            f_sum = f_req.sum(1, keepdims=True)
            f_act = f_req * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
            g_act = AIR_RHO_CP * f_act
            f_ahu = f_act.sum(1)

            dom_cool = need_c.sum(1) > need_h.sum(1)
            t_sup_row = np.where(dom_cool, t_sup_cool_f, t_sup_heat_f)[:, None]
            r_row = np.where(dom_cool, r_cool_f, MAX_RECIRCULATION)
            t_mix_row = np.where(dom_cool, t_mix_cool_f, t_mix_cap_f)

            n_cur = ca_dt_2d * ta + g_m_2d * tm + env_const
            q_rh_need = np.where(
                any_act & (g_act * t_sup_row + n_cur < (k_base_2d + g_act) * t_lo_2d),
                np.maximum(0.0, (k_base_2d + g_act) * t_lo_2d - n_cur - g_act * t_sup_row),
                0.0,
            )
            q_hyd_row = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_f[:, None] - t_sup_row)
            q_rh_cap = np.minimum(g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_row), q_hyd_row)
            q_rh = q_rh_need.clip(0.0, q_rh_cap)

            ta_next = (n_cur + q_rh + g_act * t_sup_row) / (k_base_2d + g_act)
            tm_next = one_minus_gamma_2d * tm + gamma_2d * ta_next

            max_z_f = f_act.max(1)
            p_f = (MAX_STATIC_PRESSURE_PA * (max_z_f * inv_f_vav) ** 2).clip(MIN_STATIC_PRESSURE_PA, MAX_STATIC_PRESSURE_PA)
            p_fan = f_ahu * p_f * (2.0 - r_row) / FAN_EFFICIENCY
            p_chill = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_row - t_sup_row[:, 0]) / COOLING_COP
            q_gas = q_rh.sum(1)
            dt_coil = np.maximum(2.0, t_w_f[:, None] - t_sup_row)
            fw = q_rh / (WATER_RHO_CP * dt_coil)
            dp_bar = np.where(q_gas > 20.0, ((fw.max(1) * inv_pump_den) ** 2).clip(0.005, self.dp_max), 0.0)
            p_pump = fw.sum(1) * dp_bar * pump_coeff

            dev = np.maximum(0.0, np.maximum(lo_2d - ta_next, ta_next - hi_2d))
            reg_mat = dev * 0.2 if dev.max() <= 5.0 else np.where(dev <= 5.0, dev * 0.2, 1.0 + ((dev - 5.0) * 0.2) ** 2)
            reg_k = (ow_2d * reg_mat).sum(1)
            eng_k = we_s * (p_fan + p_chill + p_pump) + wh_s * q_gas
            total_fut += reg_k + eng_k

            if _step < 2:
                tw_k = (t_sup_row + q_rh * tw_cap_div).max(1)
                tw_peak = np.maximum(tw_peak, np.where(q_gas > 20.0, tw_k, self.water_min))

            ta = ta_next
            tm = tm_next
            if not self.is_ashp:
                q_loss_s = BOILER_TANK_UA_W_PER_K * np.maximum(0.0, t_w_f - oat_s)
                tw_heat = np.minimum(self.water_max, t_w_f + BOILER_HEAT_RATE_K_PER_STEP)
                tw_idle = np.maximum(self.water_min, t_w_f - q_loss_s * DT_SEC / BOILER_TANK_CAP_J_PER_K)
                t_w_f = np.where(q_gas > 20.0, tw_heat, tw_idle)

        if is_comfort and rem_occ_steps > n_roll + 2:
            oat_end = float(oat_seq[-1])
            we_end = float(we_seq[-1])
            wh_end = float(wh_seq[-1])
            env_end = u_ext_2d * oat_end + (ta @ adj_sub_t) + q_fix_2d
            ta_drift_end = (ca_dt_2d * ta + g_m_2d * tm + env_end) * inv_k_base_2d - ta

            band_span = np.maximum(0.0, t_hi_2d - t_lo_2d)
            bank_h = np.where(ta_drift_end < -0.005, np.minimum(np.maximum(ta - t_lo_2d, 0.0), band_span), 0.0)
            bank_c = np.where(ta_drift_end > 0.005, np.minimum(np.maximum(t_hi_2d - ta, 0.0), band_span), 0.0)
            tm_ref_2d = tm_ref_z[None, :]
            bank_tm_h = np.where(ta_drift_end < -0.005, (tm - tm_ref_2d).clip(0.0, 2.5), 0.0)
            bank_tm_c = np.where(ta_drift_end > 0.005, (tm_ref_2d - tm).clip(0.0, 2.5), 0.0)

            eta_air = ca_dt * (1.0 / k_base_z)
            t_rem_sec = float(rem_occ_steps - n_roll) * DT_SEC
            tau_m = c_mass_z_sec(cm_dt_z, g_am_z)
            frac_keep = g_am_z / np.maximum(g_am_z + u_ext_z, 1.0)
            u_rem = 1.0 - np.exp(-t_rem_sec / np.maximum(tau_m, DT_SEC))

            t_ret_end = float(ta.sum() / (m_cnt * n_z))
            t_mix_end = MAX_RECIRCULATION * t_ret_end + (1.0 - MAX_RECIRCULATION) * oat_end
            cool_free = (t_ret_end - oat_end) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA) and (t_mix_end <= 286.15)

            if is_cold_all_day:
                eta_air_h = eta_air
                eta_mass_h = eta_air * frac_keep * u_rem
                wh_bank = wh_end
                eta_air_c = eta_air
                eta_mass_c = eta_mass_h
                c_cool_fut = 0.0 if cool_free else (we_end / COOLING_COP)
            else:
                eta_air_h = 0.85 * eta_air
                eta_mass_h = eta_air_h * frac_keep * (0.65 * u_rem)
                wh_bank = 0.85 * wh_end
                eta_air_c = eta_air_h
                eta_mass_c = eta_mass_h
                c_cool_fut = (
                    ((0.18 if oat_day_max > float(hi.mean()) - 2.0 else 0.05) * (we_end / COOLING_COP))
                    if cool_free
                    else 0.85 * (we_end / COOLING_COP)
                )

            val_bank = (
                wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
            )
            total_fut -= val_bank

            val_m = _ML_MODELS.get("value")
            if (
                int(_TUNE["use_ml_val"])
                and float(_TUNE["val_alpha"]) > 0.0
                and m_cnt > 1
                and val_m is not None
                and val_m.get("kind", "none") != "none"
            ):
                c_lo_m = float(lo.mean())
                c_hi_m = float(hi.mean())
                ta_mean_z = ta.mean(0)
                te_m = float(te_z.mean()) if te_z is not None else float(ta_mean_z.mean())
                oat_fc_long = self._forecast_oat_seq(oat_end, 72, max_delta=12.0)
                ua_tau_m = float(np.mean(u_ext_z / np.maximum(ca_dt, 1.0)))
                e_bk_h = float(np.sum(ca_dt * np.clip(ta_mean_z - c_lo_m, 0.0, 2.5)))
                e_bk_c = float(np.sum(ca_dt * np.clip(c_hi_m - ta_mean_z, 0.0, 2.5)))
                tm_means = tm.mean(1)
                tm_ref_m = float(tm_ref_z.mean())
                base_feat = np.array(
                    [
                        float(np.mean(ta_mean_z - c_lo_m)) / 5.0,
                        float(np.min(ta_mean_z - c_lo_m)) / 5.0,
                        float(np.max(ta_mean_z - c_hi_m)) / 5.0,
                        (tm_ref_m - c_lo_m) / 5.0,
                        (te_m - c_lo_m) / 10.0,
                        (oat_end - c_lo_m) / 20.0,
                        (float(oat_fc_long[23]) - oat_end) / 10.0,
                        (float(oat_fc_long[71]) - oat_end) / 10.0,
                        (oat_day_max - c_lo_m) / 20.0,
                        float(rem_occ_steps - n_roll) / 156.0,
                        0.0,
                        0.0,
                        we_end * 1e6,
                        wh_end * 1e6,
                        ua_tau_m,
                        e_bk_h * wh_end,
                        e_bk_c * (we_end / 3.5),
                        float(self._k_ahus),
                    ],
                    dtype=np.float64,
                )
                X_cand = np.broadcast_to(base_feat, (m_cnt, 18)).copy()
                X_cand[:, 3] = (tm_means - c_lo_m) / 5.0
                v_ref = float(_ml_predict(base_feat, val_m, clip_min=0.0))
                v_cand = _ml_predict(X_cand, val_m, clip_min=0.0)
                dv_slab = np.clip(v_cand - v_ref, -0.06, 0.06)
                total_fut += float(_TUNE["val_alpha"]) * dv_slab

        tail_min_rem = (n_roll + 1) if int(_TUNE["ctrl_v9"]) else n_roll
        if is_comfort and rem_occ_steps > tail_min_rem:
            dev_end = np.maximum(0.0, np.maximum(lo_2d - ta, ta - hi_2d))
            tail_steps = np.minimum(float(rem_occ_steps - n_roll), 2.5 + dev_end / 0.3)
            reg_e = dev_end * 0.2 if dev_end.max() <= 5.0 else np.where(dev_end <= 5.0, dev_end * 0.2, 1.0 + ((dev_end - 5.0) * 0.2) ** 2)
            total_fut += (tail_steps * ow_2d * reg_e).sum(1)

        return total_fut, tw_peak

    def _optimize_ahu(
        self,
        ctrl: dict[str, Any],
        oat_k: float,
        water_temp_now: float,
        ctx: dict[str, Any],
        w_elec: float,
        w_heat: float,
    ) -> dict[str, Any]:
        z_idx = ctrl["zone_indices"]
        a_idx = ctrl["ahu_idx"]
        n_z = len(z_idx)
        ta = self.t_air_est[z_idx]
        tm = self.t_mass_est[z_idx]

        f_prev = self.prev_zone_f_act[z_idx]
        f_prev_sum = float(np.sum(f_prev))
        t_ret_init = float(np.sum(f_prev * ta) / f_prev_sum) if f_prev_sum > 1e-4 else float(np.mean(ta)) if n_z > 0 else 294.0

        ahu_mode = ctx["ahu_modes"][a_idx] if a_idx < len(ctx["ahu_modes"]) else ctx["mode"]
        p_cap_ov = ctx.get("low_p_cap")
        if p_cap_ov is not None and float(p_cap_ov) < self._p_max_eff:
            old_pmax_eff, old_p_anc = self._p_max_eff, self._p_anchors
            self._p_max_eff = max(self._p_min_eff, float(p_cap_ov))
            self._p_anchors = np.clip(old_p_anc, self._p_min_eff, self._p_max_eff)
            try:
                sub_ctx = {**ctx, "low_p_cap": None}
                return self._optimize_ahu(ctrl, oat_k, water_temp_now, sub_ctx, w_elec, w_heat)
            finally:
                self._p_max_eff, self._p_anchors = old_pmax_eff, old_p_anc
        if n_z == 0 or ahu_mode in ("IDLE", "PRE_WAIT"):
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "f_act": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
                "tw_future_need": self.water_min,
            }

        if ahu_mode == "NIGHT_FLUSH":
            t_floor = np.maximum(ctx["target_lo"][z_idx], oat_k + 0.5)
            warm_z = (ta > t_floor + 0.15) & (oat_k < ta - 1.0)
            if not np.any(warm_z):
                return {
                    "run": 0,
                    "recirc": MAX_RECIRCULATION,
                    "t_sup_cmd": self.sup_air_max,
                    "t_sup_actual": t_ret_init,
                    "p_static": MIN_STATIC_PRESSURE_PA,
                    "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                    "g_air": np.zeros(n_z, dtype=np.float64),
                    "f_act": np.zeros(n_z, dtype=np.float64),
                    "reheat_w": np.zeros(n_z, dtype=np.float64),
                    "t_ret": t_ret_init,
                    "tw_future_need": self.water_min,
                }
            p_nf = MIN_STATIC_PRESSURE_PA
            fmax_nf = VAV_MAX_FLOW * math.sqrt(p_nf / MAX_STATIC_PRESSURE_PA)
            ca_dt_nf = self.c_air[z_idx] / DT_SEC
            g_want = np.where(
                warm_z,
                ca_dt_nf * np.maximum(0.0, ta - t_floor) / np.maximum(1.2, ta - oat_k),
                0.0,
            )
            d_nf = np.clip((g_want / AIR_RHO_CP) / max(fmax_nf, 1e-4), VAV_MIN_DAMPER, 0.85)
            f_unr = d_nf * fmax_nf
            f_act_nf = f_unr * min(1.0, AHU_MAX_FLOW / max(float(np.sum(f_unr)), 1e-6))
            f_sum_nf = float(np.sum(f_act_nf))
            t_ret_nf = float(np.sum(f_act_nf * ta) / f_sum_nf) if f_sum_nf > 1e-6 else t_ret_init
            return {
                "run": 1,
                "recirc": 0.0,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": min(oat_k, self.sup_air_max),
                "p_static": p_nf,
                "dampers": d_nf,
                "g_air": AIR_RHO_CP * f_act_nf,
                "f_act": f_act_nf,
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_nf,
                "tw_future_need": self.water_min,
            }

        lo = ctx["band_lo"][z_idx]
        hi = ctx["band_hi"][z_idx]
        t_lo = ctx["target_lo"][z_idx]
        t_hi = ctx["target_hi"][z_idx]
        ow = ctx["occ_weight"][z_idx]
        comfort_end = ctx["comfort_end"]

        ca_dt = self.c_air[z_idx] / DT_SEC
        cm_dt_z = self.c_mass[z_idx] / DT_SEC
        g_am_z = self.g_am[z_idx]
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        g_m_eff_z = g_m_eff[z_idx]
        gamma_m_z = gamma_m[z_idx]
        k_base_z = k_base[z_idx]
        u_ext_z = self.u_ext[z_idx]
        adj_sub = ctrl["adj_sub"]
        q_inter_z = self.adj_g[z_idx] @ self.t_air_est
        q_inter_ext_z = q_inter_z - (adj_sub @ ta)
        q_bias_z = self.q_bias[z_idx]

        gain_w_m2 = 10.0 if comfort_end else 2.0
        occ_w_zone = 100.0 if comfort_end else 0.0
        q_int_z = self.zone_area[z_idx] * gain_w_m2 + occ_w_zone

        q_ml_res_z = np.zeros(n_z, dtype=np.float64)
        if int(_TUNE["use_ml_res"]):
            d_ta_z = ta - self.prev_ta_res[z_idx]
            dt_res_z = self._predict_ml_res(
                z_idx, ta, tm, self.te_est[z_idx], oat_k, self.t_air_est,
                self.prev_zone_f_act[z_idx] * AIR_RHO_CP, np.zeros(n_z, dtype=np.float64),
                k_base_z, comfort_end, ctx["hour_f"], d_ta_z,
                np.full(n_z, self.off_steps_ahu[a_idx]), self.err_ema[z_idx],
            )
            q_ml_res_z = k_base_z * dt_res_z
        n_z_vec = ca_dt * ta + g_m_eff_z * tm + u_ext_z * oat_k + q_inter_z + q_int_z + q_bias_z + q_ml_res_z
        ta_free = n_z_vec / k_base_z
        tm_free = (1.0 - gamma_m_z) * tm + gamma_m_z * ta_free

        # Fast cut if all zones stay cleanly inside [t_lo, t_hi] now and next step
        q_inter_1 = adj_sub @ ta_free + q_inter_ext_z
        n_z_1_off = ca_dt * ta_free + g_m_eff_z * tm_free + u_ext_z * oat_k + q_inter_1 + q_int_z + q_bias_z
        ta_free_1 = n_z_1_off / k_base_z
        if np.all((ta_free >= t_lo) & (ta_free <= t_hi)) and np.all((ta_free_1 >= t_lo) & (ta_free_1 <= t_hi)):
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "f_act": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
                "tw_future_need": self.water_min,
            }

        h_roll = max(0, int(ctx["horizon_steps"]) - 1)
        if (
            "oat_seq" in ctx
            and len(ctx["oat_seq"]) >= h_roll
            and abs(oat_k - float(ctx["oat_k"])) < 1e-6
        ):
            oat_seq = ctx["oat_seq"][:h_roll]
            we_seq = ctx["we_seq"][:h_roll]
            wh_seq = ctx["wh_seq"][:h_roll]
        else:
            oat_seq = self._forecast_oat_seq(oat_k, h_roll, max_delta=4.0)
            we_seq, wh_seq = self._future_tariff_seq(ctx["hour_f"], ctx["day_i"], oat_seq)

        is_cold_all_day = bool(ctx.get("is_cold_all_day", True))
        oat_day_max = float(ctx.get("oat_day_max", oat_k + 6.0))
        off_regret_0 = float((ow * self._comfort_regret(ta_free, lo, hi)).sum())

        t_ret = float(np.clip(t_ret_init, float(ta.min()) - 0.5, float(ta.max()) + 0.5))
        t_mix_cap = MAX_RECIRCULATION * t_ret + (1.0 - MAX_RECIRCULATION) * oat_k

        need_cool = ta_free > t_hi
        need_heat = ta_free < t_lo
        any_cool = bool(np.any(need_cool))
        any_heat = bool(np.any(need_heat))

        t_cands_list: list[tuple[float, float]] = []
        if not any_cool:
            t_no_chill = float(np.clip(max(self.sup_air_max, t_mix_cap + 0.5), self.sup_air_min, self.sup_air_max))
            t_cands_list.append((t_no_chill, MAX_RECIRCULATION))
            if self.sup_air_min + 0.5 < t_mix_cap < self.sup_air_max - 0.5:
                t_cands_list.append((t_mix_cap, MAX_RECIRCULATION))
        else:
            t_grid = list(self._t_cmd_base)
            if self.sup_air_min + 0.1 < t_mix_cap < self.sup_air_max - 0.1:
                t_grid.append(round(t_mix_cap, 2))
            if self.sup_air_min + 0.1 < oat_k < self.sup_air_max - 0.1 and t_ret > oat_k + 1.0:
                t_grid.append(round(oat_k, 2))
            if int(_TUNE["use_shoulder_opt"]) and any_heat:
                for tx in (t_ret, float(t_lo.mean()), float(t_hi.mean()), 0.5 * (float(t_lo.mean()) + float(t_hi.mean()))):
                    t_grid.append(float(np.clip(round(tx, 2), self.sup_air_min, self.sup_air_max)))
            t_grid_arr = np.unique(np.asarray(t_grid, dtype=np.float64))
            econ_adv = t_ret - oat_k
            for tc in t_grid_arr:
                t_cands_list.append((float(tc), MAX_RECIRCULATION))
                if econ_adv > 0.3 and tc < t_ret and tc < t_mix_cap:
                    r_id = float(np.clip((tc - oat_k) / max(econ_adv, 1e-6), 0.0, MAX_RECIRCULATION))
                    if abs(r_id - MAX_RECIRCULATION) > 0.03:
                        t_cands_list.append((float(tc), r_id))
                    if any_heat and r_id < MAX_RECIRCULATION - 0.08:
                        t_cands_list.append((float(tc), 0.5 * (r_id + MAX_RECIRCULATION)))

        pairs = np.asarray(t_cands_list, dtype=np.float64)
        n_tc = len(pairs)

        t_cmd_tc = pairs[:, 0:1]
        r_tc = pairs[:, 1:2]
        t_mix_tc = r_tc * t_ret + (1.0 - r_tc) * oat_k
        t_sup_tc = np.minimum(t_mix_tc, t_cmd_tc)

        t_w_avail = self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max))
        q_hyd_cap_tc = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - t_sup_tc)

        if int(_TUNE["tight_goal"]):
            goal_off = np.clip(0.35 * self.err_ema[z_idx], 0.01, 0.03)[None, :]
        else:
            goal_off = 0.03
        t_goal_cool = np.maximum(t_lo[None, :] + 0.04, t_hi[None, :] - goal_off)
        t_goal_heat = np.minimum(t_hi[None, :] - 0.04, t_lo[None, :] + goal_off)

        need_c_tc = need_cool[None, :]
        need_h_tc = need_heat[None, :]

        can_air_cool = t_sup_tc < (t_goal_cool - 0.12)
        g_cool_tc = np.where(
            need_c_tc & can_air_cool,
            k_base_z[None, :] * (ta_free[None, :] - t_goal_cool) / np.maximum(0.15, t_goal_cool - t_sup_tc),
            0.0,
        )

        free_air_heat_tc = need_h_tc & (t_sup_tc > t_goal_heat + 0.12)
        g_free_heat_tc = np.where(
            free_air_heat_tc,
            k_base_z[None, :] * (t_goal_heat - ta_free[None, :]) / np.maximum(0.15, t_sup_tc - t_goal_heat),
            0.0,
        )
        q_heat_deficit = np.maximum(0.0, k_base_z[None, :] * (t_goal_heat - ta_free[None, :]))
        g_heat_coil_raw = np.where(
            need_h_tc & (~free_air_heat_tc),
            q_heat_deficit / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_goal_heat),
            0.0,
        )
        g_coil_hyd_cap = np.maximum(60.0, q_hyd_cap_tc / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_tc))
        g_heat_coil_tc = np.minimum(g_heat_coil_raw, g_coil_hyd_cap)

        g_req_tc = np.where(need_c_tc, g_cool_tc, np.where(need_h_tc, np.maximum(g_free_heat_tc, g_heat_coil_tc), 0.0))
        f_req_tc = g_req_tc / AIR_RHO_CP

        # Analytical Critical-Zone Static Pressure Reset (top-1 & top-2 airflow demands)
        f_sorted = np.sort(f_req_tc, axis=1)
        f1 = f_sorted[:, -1]
        f2 = f_sorted[:, -2] if n_z >= 2 else f1
        p1 = np.clip(MAX_STATIC_PRESSURE_PA * (f1 / VAV_MAX_FLOW) ** 2, self._p_min_eff, self._p_max_eff)
        p2 = np.clip(MAX_STATIC_PRESSURE_PA * (f2 / VAV_MAX_FLOW) ** 2, self._p_min_eff, self._p_max_eff)
        p_mid = 0.5 * (self._p_min_eff + p1)

        anchors = np.broadcast_to(self._p_anchors[None, :], (n_tc, len(self._p_anchors)))
        if int(_TUNE["use_fine_p"]):
            p_q25 = 0.75 * self._p_min_eff + 0.25 * p1
            p_q75 = 0.25 * self._p_min_eff + 0.75 * p1
            p_mat = np.column_stack([p1, p2, p_mid, p_q25, p_q75, anchors])
        else:
            p_mat = np.column_stack([p1, p2, p_mid, anchors])
        n_p = p_mat.shape[1]

        p_g = p_mat.reshape(-1, 1)
        t_cmd_g = np.repeat(t_cmd_tc, n_p, axis=0)
        r_g = np.repeat(r_tc, n_p, axis=0)
        t_mix_g = np.repeat(t_mix_tc, n_p, axis=0)
        t_sup_g = np.repeat(t_sup_tc, n_p, axis=0)
        q_hyd_cap_g = np.repeat(q_hyd_cap_tc, n_p, axis=0)
        f_req_g = np.repeat(f_req_tc, n_p, axis=0)
        free_air_heat = np.repeat(free_air_heat_tc, n_p, axis=0)
        need_h_2d = np.broadcast_to(need_h_tc, (n_tc, n_z)).repeat(n_p, axis=0)

        fmax_g = VAV_MAX_FLOW * np.sqrt(p_g / MAX_STATIC_PRESSURE_PA)
        dampers = np.clip(f_req_g / np.maximum(fmax_g, 1e-4), VAV_MIN_DAMPER, 1.0)

        f_unres = dampers * fmax_g
        f_sum = np.sum(f_unres, axis=1, keepdims=True)
        flow_ratio = np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_sum, 1e-6))
        f_act = f_unres * flow_ratio
        f_ahu = np.sum(f_act, axis=1)
        g_act = AIR_RHO_CP * f_act
        if int(_TUNE["exact_tret"]):
            t_ret_g = (f_act @ ta)[:, None] / np.maximum(f_ahu[:, None], 1e-6)
            t_mix_g = r_g * t_ret_g + (1.0 - r_g) * oat_k
            t_sup_g = np.minimum(t_mix_g, t_cmd_g)
            q_hyd_cap_g = HYDRAULIC_CAP_COEFF * np.maximum(0.0, t_w_avail - t_sup_g)

        q_rh_for_heat = np.where(
            need_h_2d & (~free_air_heat),
            np.maximum(0.0, (k_base_z[None, :] + g_act) * t_goal_heat - n_z_vec[None, :] - g_act * t_sup_g),
            0.0,
        )
        t_next_no_rh = (n_z_vec[None, :] + g_act * t_sup_g) / (k_base_z[None, :] + g_act)
        t_temper_lim = lo[None, :] + 0.05
        q_rh_temper = np.where(
            (~need_h_2d) & (t_next_no_rh < t_temper_lim),
            np.maximum(0.0, (k_base_z[None, :] + g_act) * t_temper_lim - n_z_vec[None, :] - g_act * t_sup_g),
            0.0,
        )
        q_rh_need = q_rh_for_heat + q_rh_temper
        q_dis_cap = g_act * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_g)
        q_rh_cap = np.minimum(q_dis_cap, q_hyd_cap_g)
        q_rh = np.clip(q_rh_need, 0.0, q_rh_cap)

        ta_next = (n_z_vec[None, :] + q_rh + g_act * t_sup_g) / (k_base_z[None, :] + g_act)
        tm_next = (1.0 - gamma_m_z[None, :]) * tm[None, :] + gamma_m_z[None, :] * ta_next

        dev0 = np.maximum(0.0, np.maximum(lo[None, :] - ta_next, ta_next - hi[None, :]))
        reg0_mat = dev0 * 0.2 if dev0.max() <= 5.0 else np.where(dev0 <= 5.0, dev0 * 0.2, 1.0 + ((dev0 - 5.0) * 0.2) ** 2)
        regret_0 = (ow[None, :] * reg0_mat).sum(1)

        p_fan_w = f_ahu * p_g[:, 0] * (2.0 - r_g[:, 0]) / FAN_EFFICIENCY
        q_cool_w = f_ahu * AIR_RHO_CP * np.maximum(0.0, t_mix_g[:, 0] - t_sup_g[:, 0])
        p_chiller_w = q_cool_w / COOLING_COP
        q_gas_w = q_rh.sum(1)
        dt_c0 = np.maximum(2.0, t_w_avail - t_sup_g)
        fw0 = q_rh / (WATER_RHO_CP * dt_c0)
        dp0 = np.where(q_gas_w > 20.0, ((fw0.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(0.005, self.dp_max), 0.0)
        p_pump_w = fw0.sum(1) * dp0 * PASCALS_PER_BAR / PUMP_EFFICIENCY
        energy_0 = w_elec * (p_fan_w + p_chiller_w + p_pump_w) + w_heat * q_gas_w

        imm_cost = regret_0 + energy_0
        m_all = ta_next.shape[0]
        if h_roll > 0 and m_all > 1:
            # 1) Lossless quantized state deduplication keeping lowest immediate-cost row per (ta_next, tm_next)
            order = np.argsort(imm_cost, kind="mergesort")
            ta_q = np.rint(ta_next * 1500.0).astype(np.int32)
            tm_q = np.rint(tm_next * 1500.0).astype(np.int32)
            seen: set[tuple[bytes, bytes]] = set()
            uniq_idx_list: list[int] = []
            for idx in order:
                key = (ta_q[idx].tobytes(), tm_q[idx].tobytes())
                if key not in seen:
                    seen.add(key)
                    uniq_idx_list.append(int(idx))

            if len(uniq_idx_list) > 16:
                # 2) Safe Pareto + linearized thermal-bank funnel down to <=16 unique states
                u_arr = np.asarray(uniq_idx_list, dtype=np.intp)
                ta_u = ta_next[u_arr]
                tm_u = tm_next[u_arr]
                eta_air_u = (ca_dt / k_base_z)[None, :]
                proxy_h = w_heat * (eta_air_u * ca_dt[None, :] * np.maximum(0.0, ta_u - t_lo[None, :]).clip(0.0, 2.0)).sum(1)
                c_cool_p = (w_elec / COOLING_COP) * (0.25 if oat_k < float(hi.mean()) else 0.85)
                proxy_c = c_cool_p * (eta_air_u * ca_dt[None, :] * np.maximum(0.0, t_hi[None, :] - ta_u).clip(0.0, 2.0)).sum(1)
                rank_score = imm_cost[u_arr] - proxy_h - proxy_c
                top_local = np.argpartition(rank_score, 14)[:14]
                keep_set = {int(u_arr[k]) for k in top_local}
                keep_set.add(int(u_arr[0]))  # min immediate total cost
                keep_set.add(int(u_arr[int(np.argmin(regret_0[u_arr]))]))  # min immediate comfort regret
                cand_idx = np.asarray(sorted(keep_set), dtype=np.intp)
            else:
                cand_idx = np.asarray(uniq_idx_list, dtype=np.intp)
        else:
            cand_idx = np.arange(m_all, dtype=np.intp)

        ta_roll = np.vstack([ta_free[None, :], ta_next[cand_idx]])
        tm_roll = np.vstack([tm_free[None, :], tm_next[cand_idx]])
        roll_fut, roll_tw = self._rollout_future_closed_loop(
            ta_roll, tm_roll, h_roll,
            oat_seq, we_seq, wh_seq,
            water_temp_now, t_ret,
            ca_dt, cm_dt_z, tm_free, g_am_z, g_m_eff_z, gamma_m_z, k_base_z, u_ext_z,
            adj_sub, q_inter_ext_z, q_int_z, q_bias_z + q_ml_res_z,
            lo, hi, t_lo, t_hi, ow, ctx["rem_occ_steps"], comfort_end,
            is_cold_all_day=is_cold_all_day, oat_day_max=oat_day_max,
            te_z=self.te_est[z_idx],
        )
        cost_off = off_regret_0 + float(roll_fut[0])
        off_tw_fut = roll_tw[:1]

        total_cost_cand = imm_cost[cand_idx] + roll_fut[1:]
        best_pos = int(np.argmin(total_cost_cand))
        best_m = int(cand_idx[best_pos])
        cost_on = float(total_cost_cand[best_pos])
        best_tw_fut = float(roll_tw[1 + best_pos])

        switch_pen = 5e-5
        if int(_TUNE["thaw_v9"]) and ahu_mode == "PRE_ACTIVE" and self.prev_ahu_on[a_idx] == 1 and np.any(ta < t_lo - 0.5):
            switch_pen = 5e-4
        if self.prev_ahu_on[a_idx] == 1:
            choose_on = cost_on <= cost_off + switch_pen
        else:
            choose_on = cost_on + switch_pen < cost_off

        if not choose_on:
            return {
                "run": 0,
                "recirc": MAX_RECIRCULATION,
                "t_sup_cmd": self.sup_air_max,
                "t_sup_actual": t_ret_init,
                "p_static": MIN_STATIC_PRESSURE_PA,
                "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                "g_air": np.zeros(n_z, dtype=np.float64),
                "f_act": np.zeros(n_z, dtype=np.float64),
                "reheat_w": np.zeros(n_z, dtype=np.float64),
                "t_ret": t_ret_init,
                "tw_future_need": float(off_tw_fut[0]),
            }

        f_best = f_act[best_m]
        f_best_sum = float(np.sum(f_best))
        t_ret_weighted = float(np.sum(f_best * ta) / f_best_sum) if f_best_sum > 1e-6 else t_ret_init

        return {
            "run": 1,
            "recirc": float(r_g[best_m, 0]),
            "t_sup_cmd": float(t_cmd_g[best_m, 0]),
            "t_sup_actual": float(t_sup_g[best_m, 0]),
            "p_static": float(p_g[best_m, 0]),
            "dampers": dampers[best_m].copy(),
            "g_air": g_act[best_m].copy(),
            "f_act": f_best.copy(),
            "reheat_w": q_rh[best_m].copy(),
            "t_ret": t_ret_weighted,
            "tw_future_need": best_tw_fut,
        }

    def _solve_hot_water_system(
        self,
        zone_reheat_w: np.ndarray,
        zone_t_sup: np.ndarray,
        water_temp_now: float,
        tw_future_need: float,
        ctx: dict[str, Any],
    ) -> tuple[int, float, float, np.ndarray, np.ndarray]:
        valves = np.zeros(self.num_zones, dtype=np.float64)
        total_reheat = float(np.sum(zone_reheat_w))
        oat_k = float(ctx["oat_k"])
        w_elec = float(ctx["w_elec"]) * self._k_ahus
        w_heat = float(ctx["w_heat"]) * self._k_ahus

        if ctx["mode"] == "COMFORT":
            self.reheat_avg_w = 0.90 * self.reheat_avg_w + 0.10 * total_reheat if self.reheat_avg_w > 0.0 else total_reheat
        elif ctx["mode"] == "IDLE":
            self.reheat_avg_w = 0.0

        rem_steps = max(0, int(ctx["rem_day_heat_steps"]))
        avg_load_w = (0.50 * self.reheat_avg_w) if ctx["mode"] == "COMFORT" else max(total_reheat, self.reheat_avg_w)
        e_rem_j = avg_load_w * DT_SEC * max(0, rem_steps - 1)

        oat_day_max = float(ctx.get("oat_day_max", oat_k + 6.0))
        is_cold_all_day = bool(ctx.get("is_cold_all_day", oat_day_max < (self.comfort_window[0] - 4.0)))

        if total_reheat <= 20.0:
            if ctx["need_boiler_prewarm"]:
                sp = ctx["prewarm_water_sp"]
            elif ctx["mode"] == "COMFORT" and (not self.is_ashp) and tw_future_need > self.water_min + 1.0 and rem_steps > 2:
                if (not is_cold_all_day) and (ctx["rem_occ_steps"] <= 8 or oat_k > self.comfort_window[0] - 8.0):
                    sp = self.water_min
                else:
                    stored_j = max(0.0, water_temp_now - self.water_min) * BOILER_TANK_CAP_J_PER_K
                    sp = min(self.water_max, max(self.water_min, tw_future_need)) if stored_j < e_rem_j else self.water_min
            else:
                sp = self.water_min
            return 0, float(np.clip(sp, self.water_min, self.water_max)), 0.0, valves, np.zeros(self.num_zones)

        t_w_need_zones = zone_t_sup + zone_reheat_w / np.maximum(HYDRAULIC_CAP_COEFF * 0.94, 1.0)
        t_w_need = float(np.clip(float(t_w_need_zones.max()), self.water_min, self.water_max))

        if self.is_ashp:
            cands = np.unique(
                np.clip(
                    np.concatenate(
                        [
                            np.linspace(t_w_need + 0.3, self.water_max, 7),
                            [t_w_need + 0.4, self.water_max],
                        ]
                    ),
                    max(self.water_min, t_w_need + 0.2),
                    self.water_max,
                )
            )
            dt_c = np.maximum(2.0, cands[:, None] - zone_t_sup[None, :])
            fw_c = zone_reheat_w[None, :] / (WATER_RHO_CP * dt_c)
            dp_c = ((fw_c.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(max(0.005, self.dp_min), self.dp_max)
            p_pump_c = fw_c.sum(1) * dp_c * PASCALS_PER_BAR / PUMP_EFFICIENCY
            best_sp = float(cands[int(np.argmin(w_elec * p_pump_c))])
            t_w_eff = best_sp
            water_sp = best_sp
        else:
            t_w_eff = float(np.clip(water_temp_now, self.water_min, self.water_max))

            tw_req_next = max(t_w_need + 0.4, tw_future_need + 0.4)
            cands = np.unique(
                np.clip(
                    np.array(
                        [
                            self.water_min,
                            t_w_need + 0.4,
                            tw_future_need + 0.4,
                            water_temp_now - 2.0,
                            water_temp_now,
                            min(self.water_max, water_temp_now + BOILER_HEAT_RATE_K_PER_STEP),
                            0.5 * (t_w_need + self.water_max),
                            self.water_max - 4.0,
                            self.water_max,
                        ],
                        dtype=np.float64,
                    ),
                    self.water_min,
                    self.water_max,
                )
            )

            q_loss_now = BOILER_TANK_UA_W_PER_K * max(0.0, water_temp_now - oat_k)
            max_burn_rate = total_reheat + q_loss_now + BOILER_TANK_CAP_J_PER_K * BOILER_HEAT_RATE_K_PER_STEP / DT_SEC
            oat_next = float(self._forecast_oat_seq(oat_k, 1, max_delta=2.0)[0])
            we_next, wh_next = self._future_tariff_seq(ctx["hour_f"], ctx["day_i"], np.array([oat_next]))
            we_n = float(we_next[0]) * self._k_ahus
            wh_n = float(wh_next[0]) * self._k_ahus

            f_duty = float(np.clip(self.reheat_avg_w / max(total_reheat, 1.0), 0.15, 1.0)) if ctx["mode"] == "COMFORT" else 1.0
            needed_rate = BOILER_TANK_CAP_J_PER_K * (cands - water_temp_now) / DT_SEC + total_reheat + q_loss_now
            burn_rate = needed_rate.clip(0.0, max_burn_rate)
            tw_next = (water_temp_now + (burn_rate - total_reheat - q_loss_now) * DT_SEC / BOILER_TANK_CAP_J_PER_K).clip(
                self.water_min, self.water_max
            )

            dt_c = np.maximum(2.0, tw_next[:, None] - zone_t_sup[None, :])
            fw_c = zone_reheat_w[None, :] / (WATER_RHO_CP * dt_c)
            dp_c = ((fw_c.max(1) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2).clip(max(0.005, self.dp_min), self.dp_max)
            p_pump_next = fw_c.sum(1) * dp_c * PASCALS_PER_BAR / PUMP_EFFICIENCY

            loss_next = BOILER_TANK_UA_W_PER_K * np.maximum(0.0, tw_next - oat_next)
            stored_useful_j = np.maximum(0.0, tw_next - self.water_min) * BOILER_TANK_CAP_J_PER_K
            charge_j = np.maximum(0.0, tw_next - max(water_temp_now, tw_req_next)) * BOILER_TANK_CAP_J_PER_K
            if is_cold_all_day:
                unabsorbable_j = np.maximum(0.0, stored_useful_j - e_rem_j) + (
                    np.where(stored_useful_j > 0.35 * e_rem_j, charge_j, 0.0) if ctx["mode"] == "COMFORT" else 0.0
                )
            else:
                unabsorbable_j = np.maximum(0.0, stored_useful_j - e_rem_j) + (
                    charge_j if ctx["mode"] == "COMFORT" else 0.0
                )
            starve_k = np.maximum(0.0, tw_req_next - tw_next)

            costs = (
                we_n * f_duty * p_pump_next
                + wh_n * loss_next
                + wh_n * (unabsorbable_j / DT_SEC)
                + wh_n * 12.0 * HYDRAULIC_CAP_COEFF * starve_k
            )
            water_sp = float(cands[int(np.argmin(costs))])

            if ctx["mode"] == "COMFORT":
                if not is_cold_all_day:
                    jit_sp = float(
                        np.clip(
                            max(t_w_need, tw_future_need if ctx["rem_occ_steps"] > 6 else self.water_min) + 0.4,
                            self.water_min,
                            self.water_max,
                        )
                    )
                    if oat_k > (self.comfort_window[0] - 9.0) or ctx["hour_f"] >= 10.0 or ctx["rem_occ_steps"] <= 8:
                        water_sp = min(water_sp, jit_sp)
                    if ctx["rem_occ_steps"] <= 4:
                        water_sp = float(self.water_min)
                elif int(_TUNE["use_tank_drain"]):
                    rem_occ_s = int(ctx["rem_occ_steps"])
                    if rem_occ_s <= 14:
                        e_rem_step_w = 0.80 * total_reheat + 0.20 * self.reheat_avg_w
                        e_rem_needed = e_rem_step_w * DT_SEC * max(0, rem_occ_s - 1)
                        t_floor_d = max(self.water_min, t_w_need + 0.5)
                        usable_j = max(0.0, water_temp_now - t_floor_d) * BOILER_TANK_CAP_J_PER_K
                        if usable_j >= 1.05 * e_rem_needed:
                            water_sp = min(water_sp, t_floor_d)
                        if rem_occ_s <= 3 and water_temp_now >= t_w_need + 1.5:
                            water_sp = float(self.water_min)

        dt_coil = np.maximum(2.0, t_w_eff - zone_t_sup)
        fw_req = zone_reheat_w / (WATER_RHO_CP * dt_coil)
        max_fw = float(np.max(fw_req))
        dp_needed = (max_fw * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2
        dp_bar = float(np.clip(dp_needed, max(0.005, self.dp_min), self.dp_max))

        denom_v = VAV_REHEAT_KV * math.sqrt(dp_bar) / 3600.0
        valves = np.clip(fw_req / max(denom_v, 1e-9), 0.0, 1.0)

        fw_actual = valves * denom_v
        actual_reheat = np.minimum(
            zone_reheat_w,
            WATER_RHO_CP * fw_actual * np.maximum(0.0, t_w_eff - zone_t_sup),
        )

        return 1, water_sp, dp_bar, valves, actual_reheat

    @staticmethod
    def _norm(val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return -1.0
        v = 2.0 * (val - lo) / (hi - lo) - 1.0
        return -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs_arr = np.asarray(obs, dtype=np.float64)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        if self.num_zones == 0 or self.num_ahus == 0:
            return {"continuous_action": continuous, "discrete_action": discrete}

        hour_f, day_i = self._decode_time(obs_arr)
        is_weekday = day_i < 5
        in_work_hours = is_weekday and (self.morning_start_hour <= hour_f < self.evening_start_hour)

        comfort_now = (
            bool(obs_arr[self.comfort_now_idx] > 0.5)
            if self.comfort_now_idx is not None
            else in_work_hours
        )
        comfort_soon = (
            bool(obs_arr[self.comfort_soon_idx] > 0.5)
            if self.comfort_soon_idx is not None
            else (is_weekday and (self.morning_start_hour - 1.0 <= hour_f < self.evening_start_hour - 1.0))
        )
        has_people = self._update_occupancy_state(obs_arr, day_i, comfort_now)

        t_meas = np.array(
            [
                self._to_kelvin(float(obs_arr[idx]), self.zone_temp_mean, self.zone_temp_std)
                for idx in self._z_temp_obs
            ],
            dtype=np.float64,
        )

        if self.global_oat_idx is not None:
            oat_k = self._to_kelvin(float(obs_arr[self.global_oat_idx]), self.oat_mean, self.oat_std)
        else:
            oat_k = self.prev_oat
        if self.step_count > 0:
            self.d_oat_ema = 0.85 * self.d_oat_ema + 0.15 * float(np.clip(oat_k - self.prev_oat, -3.0, 3.0))
        self.oat_hist_24h.append(oat_k)

        if self.hws_temp_sensor_idx is not None:
            w_raw = float(obs_arr[self.hws_temp_sensor_idx])
            if math.isfinite(w_raw) and w_raw > 250.0:
                water_temp_now = w_raw
            elif math.isfinite(w_raw) and abs(w_raw) < 10.0:
                water_temp_now = w_raw * 20.0 + 330.0
            else:
                water_temp_now = self.prev_water_temp
        else:
            water_temp_now = self.prev_water_temp

        # Online tankless-ASHP detector: step-1 instantaneous jump/drop or low-load cooldown
        if int(_TUNE["ood_v9"]):
            prev_qr = float(np.sum(self.hist_km1["q_rh"])) if self.hist_km1 is not None else 0.0
            if (
                not self.is_ashp
                and self.step_count >= 1
                and self.last_water_sp_cmd is not None
                and abs(water_temp_now - self.last_water_sp_cmd) < 0.25
                and (
                    (water_temp_now - self.prev_water_temp) > 2.7
                    or ((self.prev_water_temp - water_temp_now) > 0.8 and prev_qr < 5000.0)
                )
            ):
                self.is_ashp = True
        elif int(_TUNE["exact_tret"]):
            if (
                not self.is_ashp
                and self.step_count >= 2
                and self.last_water_sp_cmd is not None
                and abs(water_temp_now - self.last_water_sp_cmd) < 0.25
                and (
                    (water_temp_now - self.prev_water_temp) > 3.5
                    or (
                        (self.prev_water_temp - water_temp_now) > 4.0
                        and (float(np.sum(self.hist_km1["q_rh"])) < 15000.0 if self.hist_km1 is not None else False)
                    )
                )
            ):
                self.is_ashp = True
        else:
            if (
                not self.is_ashp
                and self.step_count >= 2
                and self.last_water_sp_cmd is not None
                and (water_temp_now - self.prev_water_temp) > 5.0
                and abs(water_temp_now - self.last_water_sp_cmd) < 0.5
            ):
                self.is_ashp = True

        self._hour_f = hour_f
        if self.step_count <= 12:
            self._prior_ta_hist.append(t_meas.copy())
            self._prior_oat_hist.append(float(oat_k))
            if self.step_count == 12 and not self._prior_applied and int(_TUNE["use_ml_prior"]):
                prior_m = _ML_MODELS.get("prior")
                if (
                    prior_m is not None
                    and prior_m.get("kind", "none") != "none"
                    and len(self._prior_ta_hist) >= 2
                    and self.num_zones > 0
                ):
                    ta_h = np.asarray(self._prior_ta_hist, dtype=np.float64)
                    oat_h = np.asarray(self._prior_oat_hist, dtype=np.float64)
                    d_ta = np.diff(ta_h, axis=0)
                    mean_dt = np.clip(np.mean(d_ta, axis=0), -2.0, 2.0)
                    std_dt = np.clip(np.std(d_ta, axis=0), 0.0, 2.0)
                    gap_oat = np.maximum(np.abs(np.mean(ta_h, axis=0) - float(np.mean(oat_h))), 1.0)
                    dt_per_doat = np.clip((ta_h[-1] - ta_h[0]) / gap_oat, -2.0, 2.0)
                    x_p = np.column_stack(
                        [
                            np.log1p(np.maximum(self.zone_area, 1.0) / 50.0),
                            self._ext_ratio,
                            self._int_ratio,
                            np.full(self.num_zones, float(self._num_floors) / 4.0, dtype=np.float64),
                            np.full(self.num_zones, float(self.num_zones) / 50.0, dtype=np.float64),
                            mean_dt,
                            dt_per_doat,
                            std_dt,
                        ]
                    ).astype(np.float64)
                    clip_p = float(prior_m.get("clip", 0.35))
                    pred_p = np.asarray(
                        _ml_predict(x_p, prior_m, clip_min=-clip_p, clip_max=clip_p),
                        dtype=np.float64,
                    )
                    if pred_p.ndim == 2 and pred_p.shape[1] == 2:
                        mult = np.exp(pred_p)
                        self.u_ext = np.clip(self.u_ext * mult[:, 0], self.u_ext_min, self.u_ext_max)
                        self.c_mass = np.clip(self.c_mass * mult[:, 1], self.c_mass_min, self.c_mass_max)
                        self.rls_theta[:, 2] = np.clip(
                            self.u_ext / 10.0, self.rls_theta_min[:, 2], self.rls_theta_max[:, 2]
                        )
                        self.rls_theta0[:, 2] = self.rls_theta[:, 2].copy()
                        self._prior_applied = True
        self._observer_step(t_meas)

        w_elec, w_heat = self._energy_weights(hour_f, is_weekday, oat_k)
        ctx = self._compute_step_context(
            obs=obs_arr,
            oat_k=oat_k,
            water_temp_now=water_temp_now,
            hour_f=hour_f,
            day_i=day_i,
            comfort_now=comfort_now,
            comfort_soon=comfort_soon,
            has_people=has_people,
            w_elec=w_elec,
            w_heat=w_heat,
        )

        zone_reheat_w = np.zeros(self.num_zones, dtype=np.float64)
        zone_t_sup = np.full(self.num_zones, 293.0, dtype=np.float64)
        zone_g_air = np.zeros(self.num_zones, dtype=np.float64)
        zone_f_act = np.zeros(self.num_zones, dtype=np.float64)
        tw_future_need = self.water_min

        for ctrl in self.ahu_controllers:
            a_idx = ctrl["ahu_idx"]
            ahu_oat = oat_k
            if ctrl["oat_obs_idx"] is not None:
                ahu_oat = self._to_kelvin(
                    float(obs_arr[ctrl["oat_obs_idx"]]), self.oat_mean, self.oat_std
                )

            sol = self._optimize_ahu(
                ctrl=ctrl,
                oat_k=ahu_oat,
                water_temp_now=water_temp_now,
                ctx=ctx,
                w_elec=w_elec,
                w_heat=w_heat,
            )

            discrete[ctrl["run_discrete_idx"]] = int(sol["run"])
            continuous[ctrl["temp_act_idx"]] = self._norm(
                sol["t_sup_cmd"], self.sup_air_min, self.sup_air_max
            )
            if ctrl["pressure_act_idx"] is not None:
                p_cmd = sol["p_static"] if sol["run"] == 1 else self.static_p_min
                continuous[ctrl["pressure_act_idx"]] = self._norm(
                    p_cmd, self.static_p_min, self.static_p_max
                )
            if ctrl["recirc_act_idx"] is not None:
                continuous[ctrl["recirc_act_idx"]] = self._norm(sol["recirc"], 0.0, 1.0)

            z_idx = ctrl["zone_indices"]
            for k_local, z_i in enumerate(z_idx):
                d_act_idx = self._z_damper_act[z_i]
                if d_act_idx is not None:
                    d_val = float(sol["dampers"][k_local]) if sol["run"] == 1 else 0.0
                    continuous[d_act_idx] = self._norm(d_val, 0.0, 1.0)
                zone_reheat_w[z_i] = float(sol["reheat_w"][k_local])
                zone_t_sup[z_i] = float(sol["t_sup_actual"])
                zone_g_air[z_i] = float(sol["g_air"][k_local])
                zone_f_act[z_i] = float(sol["f_act"][k_local])

            self.prev_ahu_on[a_idx] = int(sol["run"])
            self.prev_ahu_t_ret[a_idx] = float(sol["t_ret"])
            if sol["tw_future_need"] > tw_future_need:
                tw_future_need = float(sol["tw_future_need"])

        hws_run, water_sp, dp_bar, zone_valves, actual_reheat = self._solve_hot_water_system(
            zone_reheat_w=zone_reheat_w,
            zone_t_sup=zone_t_sup,
            water_temp_now=water_temp_now,
            tw_future_need=tw_future_need,
            ctx=ctx,
        )
        self.last_water_sp_cmd = water_sp

        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = int(hws_run)
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = self._norm(water_sp, self.water_min, self.water_max)
        if self.water_dp_idx is not None:
            continuous[self.water_dp_idx] = self._norm(dp_bar, self.dp_min, self.dp_max)

        for z_i in range(self.num_zones):
            r_act_idx = self._z_reheat_act[z_i]
            if r_act_idx is not None:
                continuous[r_act_idx] = self._norm(float(zone_valves[z_i]), 0.0, 1.0)

        gain_w_m2 = 10.0 if comfort_now else 2.0
        occ_gain = 100.0 if (comfort_now and has_people) else 0.0
        q_int_cur = self.zone_area * gain_w_m2 + occ_gain

        d_ta_cur = self.t_air_est - self.prev_ta_res
        off_z_cur = self.off_steps_ahu[self._z_ahu_idx].copy()

        self.hist_km2 = self.hist_km1
        self.hist_km1 = {
            "oat": oat_k,
            "q_int": q_int_cur,
            "g_air": zone_g_air,
            "t_sup": zone_t_sup,
            "q_rh": actual_reheat,
            "te_est": self.te_est.copy(),
            "is_comf": comfort_now,
            "hour_f": hour_f,
            "d_ta_prev": d_ta_cur,
            "off_z": off_z_cur,
        }

        if self.step_count == 0:
            self.te_est = t_meas.copy()
        else:
            c_ext = np.maximum(1.0, self.zone_ext_area * 1.65e5)
            ce_dt = c_ext / DT_SEC
            g_ae = self.u_ext * 2.2
            g_eo = self.u_ext * (2.2 / 1.2)
            self.te_est = np.where(
                self.zone_ext_area > 0.1,
                (ce_dt * self.te_est + g_ae * t_meas + g_eo * oat_k) / np.maximum(ce_dt + g_ae + g_eo, 1e-6),
                t_meas,
            )
        self.prev_ta_res = self.t_air_est.copy()
        ahu_on_vec = discrete[: self.num_ahus]
        self.off_steps_ahu = np.where(ahu_on_vec == 0, self.off_steps_ahu + 1.0, 0.0)
        self.prev_zone_f_act = zone_f_act
        self.prev_oat = oat_k
        self.prev_water_temp = water_temp_now
        self.step_count += 1

        continuous = np.nan_to_num(continuous, nan=-1.0, posinf=1.0, neginf=-1.0)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)

        return {
            "continuous_action": continuous,
            "discrete_action": discrete,
        }


def c_mass_z_sec(cm_dt_z: np.ndarray, g_am_z: np.ndarray) -> np.ndarray:
    """Slab thermal time constant tau_m = C_mass / G_am (seconds)."""
    return (cm_dt_z * DT_SEC) / np.maximum(g_am_z, 1.0)


if __name__ == "__main__":
    _candidates = [
        Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
        Path("/kaggle/input/neurips-2026-smart-buildings"),
    ]
    DATA_ROOT = next((p for p in _candidates if (p / "kaggle_evaluation").exists()), None)
    if DATA_ROOT is None:
        raise FileNotFoundError(
            "Data folder not found. Please attach neurips-2026-smart-buildings."
        )

    sys.path.insert(0, str(DATA_ROOT))
    sys.path.insert(0, str(DATA_ROOT / "kaggle_evaluation"))

    from kaggle_evaluation import smart_buildings_inference_server

    class SubmissionPolicy(TransferPolicy, smart_buildings_inference_server.Policy):
        def __init__(self, building_meta_data, action_spec):
            smart_buildings_inference_server.Policy.__init__(self, building_meta_data, action_spec)
            TransferPolicy.__init__(self, building_meta_data, action_spec)

    smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
        competition_data_folder=str(DATA_ROOT)
    )
