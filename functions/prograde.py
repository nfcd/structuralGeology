"""
prograde.py: a simple 2D forward model of salt tectonics driven by sediment
wedges prograding over a viscous salt layer, after the physical models of
Ge et al. (1997).

Functions:
	prograde -- run the model
	rollover_dips -- rollover plot data of a run (Ge et al., 1997, Fig. 5)

The section is divided into vertical columns. Sand wedges are poured one at a
time; between wedges, the uneven load drives the salt sideways, and the
overburden, a thin elastic plate, moves up and down with the top of the salt.
prograde returns the model history as a dictionary with the same keys as
drawl, so the runs are plotted and animated with the functions of drawl.py:
plot_section, animate_run and animate_runs.

The full references are in the docstring of prograde.
"""
import numpy as np

from drawl import horizons_at

# prograde works in the units of the physical models of Ge et al. (1997):
# lengths in cm, time in days, densities in kg/m^3, viscosity and stiffness
# in Pa s and Pa. The salt flow is computed in SI units, so these constants
# convert between the two systems.
GRAVITY = 9.81      # acceleration of gravity (m/s^2)
CM = 0.01           # metres in one centimetre
DAY = 86400.0       # seconds in one day
N_COLUMNS = 161     # number of columns of the section


# prograde has a handful of physical and geometric controls; each one is a
# named, documented keyword argument with a sensible default.
# pylint: disable-next=too-many-arguments,too-many-locals
def prograde(salt_thickness: float = 1.35,
			 cover_thickness: float = 0.6,
			 *,
			 length: float = 80.0,
			 rate: float = 1.4,
			 front_start: float = 25.0,
			 wedge_interval: float = 1.0,
			 dip: float = 4.0,
			 viscosity: float = 8.0e3,
			 stiffness: float = 3.0e3,
			 salt_density: float = 950.0,
			 sed_density: float = 1700.0,
			 times: np.ndarray = None,
			 front_history: tuple = None) -> dict:
	"""
	prograde simulates salt tectonics driven by sediment wedges prograding
	over a viscous salt layer, after the physical models of Ge et al. (1997).

	The section starts with a flat basement, a salt layer and a prekinematic
	cover layer, both of uniform thickness. Sand wedges are poured one at a
	time, as in the experiments: each new wedge fills the space below a plane
	dipping 'dip' degrees basinward, from the proximal end wall down to the
	progradation front, where it downlaps onto the present surface. Between
	wedges no sediment is added. The uneven load drives the salt sideways,
	and the overburden moves up and down with the top of the salt.

	Two pieces of physics control the deformation:
	1. The salt is a Newtonian fluid flowing in a channel with no slip at its
		top and base (Poiseuille flow). The flux between two columns is
			Q = -(H^3/(12*viscosity)) * dP/dx
		where H is the salt thickness and P the pressure in the salt.
	2. The overburden is a thin elastic plate, with a bending rigidity
		D = stiffness*h^3/12 that grows with its thickness h. It spreads the
		load of a thick wedge, but lets the thin cover over the salt bend
		easily. The pressure in the salt at a datum of depth z_datum is
			P = g*(rho_sed*h + rho_salt*(z_datum - z_ts))
				- d2/dx2(D d2z_ts/dx2)
		where z_ts is the depth of the top of the salt. The datum is the flat
		base of the salt, so z_datum - z_ts is the salt thickness H.

	The x axis runs from the distal end (x = 0) to the proximal end wall
	(x = length), so the wedges prograde from right to left, as in the
	figures of Ge et al. (1997). Depths are positive downwards from the
	initial top of the cover (depth = 0). Units are those of the experiments:
	cm, days, kg/m^3, Pa s and Pa.

	USE: res = prograde(salt_thickness, cover_thickness, length=length,
						rate=rate, front_start=front_start,
						wedge_interval=wedge_interval, dip=dip,
						viscosity=viscosity, stiffness=stiffness,
						salt_density=salt_density, sed_density=sed_density,
						times=times, front_history=front_history)
		All arguments after cover_thickness must be given by keyword.

	salt_thickness = initial thickness of the salt (cm). Default 1.35.
	cover_thickness = initial thickness of the prekinematic cover (cm).
		Default 0.6.
	length = length of the section (cm). Default 80.
	rate = rate of progradation (cm/day). Default 1.4.
	front_start = distance of the front of the first wedge from the proximal
		end wall (cm). Default 25.
	wedge_interval = time between two wedges (days). Every wedge_interval
		days, a new wedge is poured, with its front rate*wedge_interval
		further into the basin. Wedges whose front would lie beyond the
		distal end of the section are not poured. Default 1.
	dip = depositional dip of the wedges (degrees). Default 4.
	viscosity = salt viscosity (Pa s). Default 8e3.
	stiffness = effective Young's modulus of the overburden (Pa), which sets
		its bending rigidity. Default 3e3.
	salt_density = density of the salt (kg/m^3). Default 950 (silicone).
	sed_density = density of the sediment (kg/m^3). Default 1700 (sand).
	times = times at which the state is stored (days). The run ends at the
		last one. Default: every day for 20 days.
	front_history = optional (times, distances) arrays: the distance of the
		front from the proximal end wall (cm) through time (days), as a
		staircase in which every jump of the front is a new wedge (Ge et al.,
		1997, Fig. 2). If given, it replaces rate, front_start and
		wedge_interval. Default None.

	RETURNS a dictionary with one row per stored time (row 0 is the initial
	state, before the first wedge), which plot_section, animate_run and
	animate_runs of drawl.py can read:
		"x": column positions (cm).
		"time": stored times (days).
		"front": x position of the front at each stored time.
		"wedge_times": times at which the wedges were poured (days).
		"base_salt", "top_salt", "surface": depth (cm) of the base and top of
			the salt and of the sediment surface.
		"salt_thickness", "sed_thickness": thickness (cm) of the salt and of
			the overburden.
		"layers": thickness (cm) of the cover (layer 0) and of every wedge
			(layer k), at each stored time; wedges not yet poured have zero
			thickness.
		"isopachs": thickness of every wedge at the end of the run.
		"horizons": depth of every stratigraphic interface at the end.
		"units": "cm".

	References:
	Ge, H., Jackson, M.P.A., Vendeville, B.C., 1997. Kinematics and dynamics
	of salt tectonics driven by progradation. AAPG Bulletin 81, 398-423.
	Peel, F.J., 2014. How do salt withdrawal minibasins form? Insights from
	forward modelling, and implications for hydrocarbon migration.
	Tectonophysics 630, 222-235.
	"""
	# ---- section and stored times ----------------------------------------
	x = np.linspace(0.0, length, N_COLUMNS)    # column positions (cm)
	dx = x[1] - x[0]
	base_salt = np.full(N_COLUMNS, salt_thickness + cover_thickness)
	salt_thk = np.full(N_COLUMNS, float(salt_thickness))
	if times is None:
		times = np.arange(0.0, 21.0)
	times = np.union1d([0.0], np.asarray(times, dtype=float))

	# ---- wedges: when they are poured and where their front is ------------
	wedge_times, wedge_fronts = _wedges(front_history, rate, front_start,
										wedge_interval, times[-1])
	# no wedge can reach beyond the distal end of the section
	inside = wedge_fronts < length
	wedge_times, wedge_fronts = wedge_times[inside], wedge_fronts[inside]
	front_x = length - wedge_fronts            # x of the front of each wedge

	# layers[0] is the cover, layers[k] wedge k. Their sum is the overburden
	layers = np.zeros((wedge_times.size + 1, N_COLUMNS))
	layers[0] = cover_thickness

	hist = _new_history(times.size, layers.shape[0], N_COLUMNS)
	_record(hist, 0, base_salt, salt_thk, layers)

	# ---- time loop -------------------------------------------------------
	# Time advances in steps no longer than MAX_STEP, never straddling a
	# stored time or the pouring of a wedge. Each step is solved implicitly,
	# so it is stable whatever its length.
	breaks = np.union1d(times, wedge_times)
	n_poured = 0                               # wedges poured so far
	t = 0.0
	for f in range(1, times.size):
		while t < times[f] - 1e-9:
			# pour the wedges due now
			while n_poured < wedge_times.size and wedge_times[n_poured] <= t + 1e-9:
				surface = base_salt - salt_thk - layers.sum(axis=0)
				layers[n_poured + 1] = _wedge(x, surface, front_x[n_poured],
											  np.tan(np.radians(dip)))
				n_poured += 1
			# advance to the next break, in steps of at most MAX_STEP
			t_next = breaks[np.searchsorted(breaks, t + 1e-9)]
			dt = min(MAX_STEP, t_next - t)
			salt_thk = _salt_step(salt_thk, layers.sum(axis=0), dt, dx,
								  (viscosity, stiffness, salt_density,
								   sed_density))
			t += dt
		_record(hist, f, base_salt, salt_thk, layers)

	# depth of every stratigraphic interface at the end, stacked up from the
	# top of the salt (row 0) to the sediment surface (last row)
	top_salt = base_salt - salt_thk
	horizons = top_salt - np.vstack((np.zeros(N_COLUMNS),
									 np.cumsum(layers, axis=0)))

	# front at each stored time: that of the last wedge poured
	poured = np.searchsorted(wedge_times, times, side="right") - 1
	front = np.where(poured >= 0, front_x[np.maximum(poured, 0)], length)

	return {"x": x,
			"time": times,
			"front": front,
			"wedge_times": wedge_times,
			"base_salt": hist["base_salt"],
			"top_salt": hist["top_salt"],
			"salt_thickness": hist["salt_thickness"],
			"sed_thickness": hist["sed_thickness"],
			"surface": hist["surface"],
			"isopachs": layers[1:].copy(),
			"layers": hist["layers"],
			"horizons": horizons,
			"units": "cm"}


MAX_STEP = 0.02     # longest time step (days)


def _wedges(front_history, rate: float, front_start: float,
			interval: float, end: float) -> tuple:
	"""
	_wedges returns the times (days) at which the wedges are poured and the
	distance of their fronts from the proximal end wall (cm).

	With a front history (a staircase of times and distances), a wedge is
	poured at the start and at every jump of the front. Otherwise, a wedge
	is poured every 'interval' days, with its front advancing at 'rate'.
	"""
	if front_history is not None:
		t_hist, d_hist = (np.asarray(a, dtype=float) for a in front_history)
		# a jump: two consecutive points at the same time, the front advancing
		jump = (np.diff(t_hist) == 0.0) & (np.diff(d_hist) > 0.0)
		w_times = np.concatenate(([t_hist[0]], t_hist[1:][jump]))
		w_fronts = np.concatenate(([d_hist[0]], d_hist[1:][jump]))
	else:
		w_times = np.arange(0.0, end, interval)
		w_fronts = front_start + rate*w_times
	keep = w_times < end
	return w_times[keep], w_fronts[keep]


def _wedge(x: np.ndarray, surface: np.ndarray, x_front: float,
		   tan_dip: float) -> np.ndarray:
	"""
	_wedge returns the thickness (cm) of a new wedge in each column.

	The wedge fills the space between the present surface and a plane that
	passes through the surface at the front (the downlap) and rises landward
	with the depositional dip:

		z(x) = z_front + tan_dip*(x_front - x)

	Depths are positive downwards. Basinward of the downlap the plane lies
	below the surface, so nothing is deposited there.
	"""
	z_front = np.interp(x_front, x, surface)
	plane = z_front + tan_dip*(x_front - x)
	return np.maximum(surface - plane, 0.0)


def _salt_step(salt_thk: np.ndarray, sed_thk: np.ndarray, dt: float,
			   dx: float, materials: tuple) -> np.ndarray:
	"""
	_salt_step moves salt between columns during a time step dt (days) and
	returns the new salt thickness (cm).

	The salt flows down the gradient of its pressure P (Pa), with the
	Poiseuille flux Q = -c dP/dx, c = H^3/(12*viscosity). The change of salt
	thickness is dH/dt = -dQ/dx = d/dx(c dP/dx) = A P, where A is a
	diffusion-like operator. The pressure is evaluated at the flat base of
	the salt (the datum), where the top of the salt is at depth base - H,
	so

		P = g*rho_sed*h + g*rho_salt*H + (D H'')''

	The first term is the weight of the overburden (thickness h), the second
	the weight of the salt, and the third the resistance of the overburden,
	an elastic plate of rigidity D = E h^3/12, to bending (it pushes down
	where the plate is bent upward, and up where it is bent downward).

	The step is implicit: P is evaluated with the new thickness H + dH, which
	gives the linear system

		(I - dt*g*rho_salt*A - dt*A*B) dH = dt*A*P(H)

	where A is the flow operator (_flow_operator) and B the bending operator,
	(D v'')'' (_bending_operator). The conductance c is taken
	from the old thickness. Implicit steps are stable whatever dt, which lets
	the model take long steps. A step that would leave a column with
	negative salt is repeated with half the time.

	materials = (viscosity, stiffness, salt_density, sed_density)
	"""
	viscosity, stiffness, rho_salt, rho_sed = materials
	h_salt = salt_thk*CM                         # salt thickness (m)
	flow = _flow_operator(h_salt, viscosity, dx*CM)
	bend = _bending_operator(sed_thk*CM, stiffness, dx*CM)

	# pressure at the base of the salt with the present thickness
	press = GRAVITY*(rho_sed*sed_thk*CM + rho_salt*h_salt) + bend @ h_salt

	while True:
		dts = dt*DAY                             # s
		# solve (I - dt*g*rho_salt*A - dt*A*B) dH = dt*A*P
		dh = np.linalg.solve(np.eye(salt_thk.size)
							 - dts*GRAVITY*rho_salt*flow - dts*(flow @ bend),
							 dts*(flow @ press))
		# accept the step unless a column would hold negative salt
		if (h_salt + dh).min() > -1e-6*CM or dt < 1e-6:
			return np.maximum(h_salt + dh, 0.0)/CM
		dt *= 0.5


def _flow_operator(h_salt: np.ndarray, viscosity: float,
				   dxm: float) -> np.ndarray:
	"""
	_flow_operator returns the matrix A of the salt flow, A v = d/dx(c dv/dx),
	with the Poiseuille conductance c = H^3/(12*viscosity) on the faces
	between columns (m^3/(Pa s)). The thinner neighbour controls c, so a
	weld (H = 0) blocks the flow. The ends of the model are closed.

	h_salt = salt thickness (m); dxm = column spacing (m)
	"""
	n = h_salt.size
	c = np.minimum(h_salt[:-1], h_salt[1:])**3/(12.0*viscosity)
	flow = np.zeros((n, n))
	i = np.arange(n - 1)
	flow[i, i] -= c          # each face takes salt from its left column ...
	flow[i, i + 1] += c
	flow[i + 1, i + 1] -= c  # ... and from its right column, as P dictates
	flow[i + 1, i] += c
	return flow/dxm**2


def _bending_operator(h_sed: np.ndarray, stiffness: float,
					  dxm: float) -> np.ndarray:
	"""
	_bending_operator returns the matrix B of the bending of the overburden,
	B v = (D v'')'', an elastic plate of rigidity D = stiffness*h^3/12 (N m),
	where h is the thickness of the overburden. Second differences are taken
	at the interior columns only, so the ends of the plate are free (no
	bending moment).

	h_sed = thickness of the overburden (m); dxm = column spacing (m)
	"""
	n = h_sed.size
	second = np.zeros((n - 2, n))              # v'' at the interior columns
	j = np.arange(n - 2)
	second[j, j] = 1.0
	second[j, j + 1] = -2.0
	second[j, j + 2] = 1.0
	second /= dxm**2
	rigidity = stiffness*h_sed[1:-1]**3/12.0
	return second.T @ (rigidity[:, None]*second)


def _new_history(n_times: int, n_layers: int, npx: int) -> dict:
	"""
	_new_history returns the arrays that store the state of a prograde run
	at each of its n_times stored times. n_layers counts the cover and the
	wedges.
	"""
	hist = {key: np.zeros((n_times, npx))
			for key in ("base_salt", "top_salt", "salt_thickness",
						"sed_thickness", "surface")}
	hist["layers"] = np.zeros((n_times, n_layers, npx))
	return hist


def _record(hist: dict, frame: int, base_salt: np.ndarray,
			salt_thk: np.ndarray, layers: np.ndarray) -> None:
	"""
	_record stores the state of a prograde run at one stored time. The
	thickness of the overburden is the sum of its layers, and the top of the
	salt and the sediment surface follow from the base of the salt and the
	salt and overburden thicknesses.
	"""
	sed_thk = layers.sum(axis=0)
	top_salt = base_salt - salt_thk
	hist["base_salt"][frame] = base_salt
	hist["top_salt"][frame] = top_salt
	hist["salt_thickness"][frame] = salt_thk
	hist["sed_thickness"][frame] = sed_thk
	hist["surface"][frame] = top_salt - sed_thk
	hist["layers"][frame] = layers


def rollover_dips(res: dict, step: int = -1,
				  min_thickness: float = 0.02) -> tuple:
	"""
	rollover_dips computes the data of a rollover plot (Ge et al., 1997,
	Fig. 5) from a prograde run: the maximum basinward dip of the top of each
	wedge vs. the distance of that point from the present progradation
	front.

	USE: dist, dip, layer = rollover_dips(res, step, min_thickness)

	res = dictionary returned by prograde
	step = stored time to analyse; -1 (default) is the last one
	min_thickness = only columns where the wedge is thicker than this (cm)
		are used, so the top of a wedge is not confused with an older
		surface where the wedge is absent. Default 0.02.

	RETURNS:
		dist = distance (cm) of the point of maximum dip landward of the
			present front, taken as the downlap point of the youngest wedge
		dip = maximum basinward dip (degrees, true scale) of each wedge top
		layer = index of each wedge (1 = oldest)
	"""
	x = res["x"]
	# interfaces from the top of the salt (row 0) upwards: row k + 1 is the
	# top of layer k (row 1 is the top of the cover)
	hor = horizons_at(res, step)
	n_wedges = hor.shape[0] - 2
	layers = res["layers"][step][:n_wedges + 1]

	front = _present_front(x, layers, min_thickness, res["front"][step])

	dist, dip, layer = [], [], []
	for k in range(1, n_wedges + 1):
		present = layers[k] > min_thickness     # where wedge k exists
		if not present.any():
			continue
		# dip of the top of wedge k. Depth is positive downwards and the
		# basin is towards x = 0, so a basinward dip has a negative slope
		# d(depth)/dx; the sign is flipped to make it positive
		dips = -np.degrees(np.arctan(np.gradient(hor[k + 1], x)))
		dips[~present] = -np.inf               # ignore columns without wedge k
		i = np.argmax(dips)
		dist.append(x[i] - front)
		dip.append(dips[i])
		layer.append(k)
	return np.array(dist), np.array(dip), np.array(layer)


def _present_front(x: np.ndarray, layers: np.ndarray,
				   min_thickness: float, fallback: float) -> float:
	"""
	_present_front returns the x position of the present progradation front,
	taken as the downlap point of the youngest wedge poured so far: the most
	distal (lowest x) column where that wedge is thicker than min_thickness.
	layers is the layer stack (row 0 the cover). If no wedge is thick
	enough, it returns fallback (the model front).
	"""
	for youngest in layers[:0:-1]:          # youngest wedge first
		present = np.nonzero(youngest > min_thickness)[0]
		if present.size:
			return x[present.min()]
	return fallback
