"""
drawl.py: a simple 2D forward model of salt-withdrawal minibasins, and
functions to plot and animate salt-tectonics column models.

Model:
	drawl -- salt-withdrawal minibasins under aggradation to a rising base
		level (DRAWL scheme of Peel, 2014). Dimensionless.

The section is divided into vertical columns. Lateral changes of the load on
top of the salt drive lateral salt flow between columns, and the sediment
cover moves vertically with the top of the salt. The model history is
returned as a dictionary, which the plotting functions read:
	plot_section -- draw one section (time step) of a run
	animate_run -- animate one run
	animate_runs -- animate several runs together, one panel each
	horizons_at -- depth of every stratigraphic interface at one time step
	load_peel_cmap -- stratal colormap of Peel (2014)

The plotting functions also accept runs of prograde (prograde.py), which
returns a dictionary with the same keys.

The full reference is in the docstring of drawl.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import Colormap, LinearSegmentedColormap
from scipy.interpolate import PchipInterpolator


# drawl mirrors the inputs of Peel's DRAWL spreadsheet, so it has many
# parameters, and many intermediate arrays for clarity of the scheme.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def drawl(base_salt: np.ndarray,
		  seed_thickness: np.ndarray,
		  n_steps: int = 32,
		  base_level_rise: float = 0.375,
		  viscosity: float = 7.0,
		  density_contrast: float = 1.26,
		  salt_density: float = 2.1,
		  flow_exponent: float = 1.0,
		  dx: float = 1.0,
		  load_smoothing: int = 3) -> dict:
	"""
	drawl simulates the growth of salt-withdrawal minibasins with a simple
	forward model, following the DRAWL scheme of Peel (2014).

	The model is 2D and scale independent. A layer of salt is overlain by a
	layer of sediment. Lateral variations in the sediment load set up a
	halostatic head gradient in the salt; the salt flows laterally in
	response, the sediment cover moves vertically to accommodate the salt
	movement, and a new sediment layer is deposited up to a rising, horizontal
	base level. Repeating this creates withdrawal minibasins, salt highs,
	welds and turtle anticlines.

	All quantities are depths (positive downwards) measured from the initial,
	horizontal sediment surface, which is taken as the datum (depth = 0). The
	base level rises by 'base_level_rise' at every time step, which is modelled
	as a uniform subsidence of the whole model relative to that fixed datum.
	The model is dimensionless (Peel, 2014, Appendix B): densities, viscosity
	and lengths are relative numbers, not physical units.

	USE: res = drawl(base_salt, seed_thickness, n_steps, base_level_rise,
					 viscosity, density_contrast, salt_density, flow_exponent,
					 dx, load_smoothing)

	base_salt = 1 x npx array with the initial depth to the base of the salt
		at each column (structure of the base of the salt).
	seed_thickness = 1 x npx array with the initial thickness of the suprasalt
		sediment (the seed/pre-kinematic layer). Since the initial surface is
		flat at depth 0, this is also the initial depth to the top of the salt.
		The initial salt thickness is base_salt - seed_thickness and must be
		>= 0 everywhere. A small lateral perturbation in this layer is the seed
		that nucleates a minibasin.
	n_steps = number of time steps (iterations). Default 32.
	base_level_rise = rise of the sediment base level per time step, i.e. the
		accommodation created per step. Default 0.375.
	viscosity = effective salt viscosity factor, eta in Eq. 2 of Peel (2014).
		Larger values slow the salt flow. Also controls
		numerical stability (see NOTE). Default 7.0.
	density_contrast = ratio of sediment density to salt density,
		rho_sed/rho_salt. Values > 1 mean the sediment is denser than the salt 
		and will drive withdrawal. Default 1.26.
	salt_density = rho_salt. As the model is dimensionless only
		the sediment/salt density contrast matters; this simply sets the
		scale. Default 2.1.
	flow_exponent = exponent k of the dependence of salt flux on salt
		thickness in the flow law, Q ~ (dP/dx)*H^k/eta (Peel, 2014, Eq. 2). 
		k = 1 (default) gives the geologically realistic
		shear-thinning behaviour Peel adopts; k = 3 is Newtonian (plane
		Poiseuille) flow, which does not weld.
	dx = horizontal spacing between columns, d in Eq. 2. Default 1.0.
	load_smoothing = width (in columns) of a moving-average filter applied to
		the sediment load before computing the head gradient. 3 (default) is
		the value used in Peel's DRAWL spreadsheet: it spreads the load
		laterally, mimicking a minor cover strength and damping
		short-wavelength numerical noise. Set to 1 for the idealised cover with
		no strength.

	RETURNS a dictionary with the model evolution (histories have n_steps+1
	rows: row 0 is the initial state, row i the state after step i):
		"x": 1 x npx array of column x coordinates.
		"base_salt": (n_steps+1) x npx array, depth to the base of the salt.
		"top_salt": (n_steps+1) x npx array, depth to the top of the salt
			(= base of the sediment pile).
		"salt_thickness": (n_steps+1) x npx array, salt thickness. A value of
			0 marks a weld.
		"sed_thickness": (n_steps+1) x npx array, total suprasalt sediment
			thickness.
		"isopachs": n_steps x npx array, thickness of the sediment layer
			deposited at each time step (row i = layer deposited in step i+1).
		"horizons": (n_steps+2) x npx array with the depth of every
			stratigraphic interface at the final time, for plotting the
			finished section. Row 0 is the top of the salt (deepest), rows
			1..n_steps+1 are the tops of the seed layer and of each deposited
			layer, and the last row is the sediment surface. Deposition adds
			at the top, so successive rows young upwards.

	NOTE: The scheme is explicit, so it can go unstable if the salt flux per
		step is too large. Stability roughly requires
		(density_contrast - 1)*salt_density*max(salt_thickness)/viscosity to be
		less than about 0.5*dx^2; if results look noisy, raise 'viscosity' or
		'dx', or lower 'base_level_rise'. The two ends of the model are closed
		(no salt flux across them), so total salt is conserved except for the
		small amount lost when a cell welds (its thickness is clamped at 0).

	Reference:
	Peel, F.J., 2014. How do salt withdrawal minibasins form? Insights from
	forward modelling, and implications for hydrocarbon migration.
	Tectonophysics 630, 222-235. 
	"""
	# input geometry
	base_salt = np.asarray(base_salt, dtype=float).ravel()
	top_salt = np.asarray(seed_thickness, dtype=float).ravel()
	if base_salt.shape != top_salt.shape:
		raise ValueError("base_salt and seed_thickness must have equal length")
	npx = base_salt.size
	if npx < 3:
		raise ValueError("the model needs at least 3 columns")

	# salt thickness (H) and sediment pile thickness (sigma)
	salt_thk = base_salt - top_salt
	if np.any(salt_thk < 0.0):
		raise ValueError("base_salt must be >= seed_thickness at every column "
						 "(salt thickness cannot be negative)")
	sed_thk = top_salt.copy()  # surface at depth 0, so pile thickness = top_salt

	# sediment density from the contrast
	sed_density = density_contrast*salt_density

	# history arrays; row 0 is the initial state
	base_salt_h = np.zeros((n_steps + 1, npx))
	top_salt_h = np.zeros((n_steps + 1, npx))
	salt_thk_h = np.zeros((n_steps + 1, npx))
	sed_thk_h = np.zeros((n_steps + 1, npx))
	isopachs = np.zeros((n_steps, npx))
	base_salt_h[0], top_salt_h[0] = base_salt, top_salt
	salt_thk_h[0], sed_thk_h[0] = salt_thk, sed_thk

	# time loop (Fig. 6 of Peel, 2014)
	for i in range(1, n_steps + 1):
		# halostatic head at a constant reference datum below the model. The
		# common datum term drops out of the gradient, leaving the driving
		# head as (sediment load) - (salt load above the top of salt); see
		# Eq. 1 and the "documentation" sheet of DRAWL. When the cover is not
		# emergent (sed_thk == top_salt) this reduces to the classic
		# differential load (rho_sed - rho_salt)*sediment_thickness.
		head = sed_density*sed_thk - salt_density*top_salt
		head = _smooth(head, load_smoothing)

		# lateral salt flux across the npx-1 faces between columns (Eq. 2).
		# The salt thickness at a face is the smaller of the two neighbours,
		# so a welded cell (thickness 0) blocks flow.
		face_thk = np.minimum(salt_thk[:-1], salt_thk[1:])
		flux = (head[:-1] - head[1:])*face_thk**flow_exponent/(dx*viscosity)

		# net gain of salt per column = inflow from the left face - outflow to
		# the right face. Closed ends conserve the salt area.
		net_gain = np.zeros(npx)
		net_gain[1:] += flux
		net_gain[:-1] -= flux

		# update the salt: redistribute, then clamp welds at zero thickness
		salt_thk = np.maximum(salt_thk + net_gain, 0.0)
		# base level rises: model subsides relative to the fixed datum
		base_salt = base_salt + base_level_rise
		# the top of the salt follows the base and the new salt thickness
		top_salt = base_salt - salt_thk
		# deposit sediment, filling any space up to base level (depth 0); no
		# erosion where the cover has been pushed above base level
		isopach = np.maximum(top_salt - sed_thk, 0.0)
		sed_thk = sed_thk + isopach

		base_salt_h[i], top_salt_h[i] = base_salt, top_salt
		salt_thk_h[i], sed_thk_h[i] = salt_thk, sed_thk
		isopachs[i - 1] = isopach

	# stratigraphic interfaces at the final time, stacked up from the top of
	# the salt. Layer thicknesses are the seed layer followed by the isopachs.
	layers = np.vstack((sed_thk_h[0], isopachs))          # (n_steps+1, npx)
	horizons = top_salt - np.vstack((np.zeros(npx),
									 np.cumsum(layers, axis=0)))

	return {"x": np.arange(npx)*dx,
			"base_salt": base_salt_h,
			"top_salt": top_salt_h,
			"salt_thickness": salt_thk_h,
			"sed_thickness": sed_thk_h,
			"isopachs": isopachs,
			"horizons": horizons}


def _smooth(y: np.ndarray, window: int) -> np.ndarray:
	"""
	_smooth returns a moving average of y over an odd number of columns,
	preserving the array length. Edges are handled by reflection, as in Peel's
	DRAWL spreadsheet. A window of 1 or less returns y unchanged.
	"""
	if window is None or window <= 1:
		return y
	# force an odd window so the average is centred
	window = int(window)
	if window % 2 == 0:
		window += 1
	pad = window//2
	ypad = np.pad(y, pad, mode="reflect")
	kernel = np.ones(window)/window
	return np.convolve(ypad, kernel, mode="valid")


# path to a colormap similar to Peel (2014)
_CMAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
						  "..", "data", "minibasins", "peel_colormap.csv")


def load_peel_cmap(path: str = _CMAP_PATH) -> Colormap:
	"""
	load_peel_cmap builds the stratal colormap of Peel (2014), running from the
	oldest bed (yellow-orange) through green and blue to the youngest.

	USE: cmap = load_peel_cmap(path)

	path = csv file with one R,G,B row per colour stop, oldest to youngest.
		Defaults to data/minibasins/peel_colormap.csv.

	NOTE: falls back to a bright rainbow if the file is missing.
	"""
	try:
		stops = np.loadtxt(path, delimiter=",")
	except OSError:
		stops = plt.get_cmap("hsv")(np.linspace(0.0, 0.66, 9))[:, :3]
	return LinearSegmentedColormap.from_list("peel", stops)

# load the Peel colormap once, so it is available for all calls to plot_section
peel_cmap = load_peel_cmap()


def horizons_at(res: dict, step: int = -1) -> np.ndarray:
	"""
	horizons_at returns the depth of every stratigraphic interface at one time
	step of a drawl run, stacked up from the top of the salt (row 0) to the
	sediment surface (last row).

	USE: hor = horizons_at(res, step)

	res = dictionary returned by drawl or prograde
	step = time step; -1 (default) is the final one
	"""
	top_salt = res["top_salt"][step]
	if "layers" in res:
		# prograde stores the whole layer stack at every frame (layers not
		# yet deposited have zero thickness, and erosion may have thinned
		# older layers)
		layers = res["layers"][step]
	else:
		# drawl deposits one layer per time step
		n = res["isopachs"].shape[0] if step == -1 else step
		seed = res["sed_thickness"][0]
		layers = np.vstack((seed, res["isopachs"][:n]))
	return top_salt - np.vstack((np.zeros_like(top_salt),
								 np.cumsum(layers, axis=0)))


def _shallowest(res: dict) -> float:
	"""
	_shallowest returns the shallowest depth reached during a run: the
	sediment surface (prograde) or bald salt above the datum (drawl).
	"""
	shallow = min(res["top_salt"].min(), 0.0)
	if "surface" in res:
		shallow = min(shallow, res["surface"].min())
	return shallow


def _frame_label(res: dict, i: int) -> str:
	"""
	_frame_label returns the label of frame i of a run: the time in days for
	prograde, the step number for drawl.
	"""
	if "time" in res:
		return f"day {res['time'][i]:.1f} / {res['time'][-1]:.1f}"
	return f"step {i} / {res['base_salt'].shape[0] - 1}"


def _refine(x: np.ndarray, y: np.ndarray, factor: int) -> tuple:
	"""
	_refine upsamples y(x) onto a finer grid using a shape-preserving (PCHIP)
	spline, so that the horizons plot as smooth curves rather than as the raw
	piecewise-linear model output. A factor <= 1 returns the input unchanged.
	"""
	if factor <= 1:
		return x, y
	xf = np.linspace(x[0], x[-1], (x.size - 1)*factor + 1)
	return xf, PchipInterpolator(x, y)(xf)


# plot_section exposes every display option as a documented argument.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def plot_section(res: dict, step: int = -1, ax=None, cmap=None,
				 refine: int = 8, salt_color: str = "cyan",
				 layers_per_cycle: int = None, title: str = "",
				 ve: float = 0.5, ylim: tuple = None, width: float = 13.0,
				 set_aspect: bool = True, line_color: str = None,
				 xlim: tuple = None):
	"""
	plot_section draws one section of a drawl run in the style of Peel (2014):
	salt in cyan, basement in grey, and the suprasalt sediments coloured by age.

	USE: ax = plot_section(res, step, ax, cmap, refine, salt_color,
						   layers_per_cycle, title, ve, ylim, width, set_aspect,
						   line_color, xlim)

	res = dictionary returned by drawl or prograde
	step = time step to draw; -1 (default) is the final one
	ax = axis handle; a new figure is created if None
	cmap = Colormap or colormap name; defaults to peel_cmap
	refine = display upsampling factor: the horizons are drawn through a
		shape-preserving spline on refine times as many points, giving the
		smooth contacts of Peel's figures. 1 plots the raw, angular model
		output. This is purely cosmetic and does not touch the model; the
		physical smoothing of the load is drawl's load_smoothing or
		prograde's cover_strength.
	salt_color = colour of the salt
	layers_per_cycle = if an integer, repeat the colours every that many layers
		instead of running one gradient over the whole stratigraphy
	title = axis title
	ve = vertical exaggeration; the same value is used by animate_run, so a
		single section and an animation frame are drawn at the same scale.
	ylim = (deep, shallow) depth limits; if None they are taken from the frame.
	width = width, in inches, of the figure created when ax is None.
	set_aspect = if True, fix the box aspect from 've' so the scale is exact;
		set False to let the section fill a supplied axis (e.g. in a grid).
	line_color = if given, draw every layer boundary, the top and base of the
		salt in this colour, as in a line drawing. Default None (no lines).
	xlim = (left, right) distance limits, to show only part of the section.
		Default None (the whole section). The vertical exaggeration 've'
		applies to the window shown.

	NOTE: beds are coloured by their absolute age over the whole run, so a bed
		keeps its colour as the model evolves.
	"""
	x = res["x"]
	hor = horizons_at(res, step)
	base = res["base_salt"][step]
	if xlim is None:
		xlim = (x.min(), x.max())
	xspan = xlim[1] - xlim[0]
	if ylim is None:
		deep = base.max() + 1.0          # deepest point (bottom of the section)
		shallow = hor[-1].min()          # shallowest (sediment surface)
	else:
		deep, shallow = ylim
	box = (deep - shallow)*ve/xspan
	if ax is None:
		_, ax = plt.subplots(figsize=(width, width*box + 1.4))
	n = hor.shape[0]
	if cmap is None:
		cmap = peel_cmap
	cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
	xf, base_f = _refine(x, base, refine)
	hor_f = np.vstack([_refine(x, hor[k], refine)[1] for k in range(n)])
	ax.fill_between(xf, base_f, deep, color="0.72")            # basement
	ax.fill_between(xf, hor_f[0], base_f, color=salt_color)    # salt
	n_total = res["isopachs"].shape[0] + 1   # seed + every deposited layer
	for k in range(n - 1):                   # sediments, oldest to youngest
		if layers_per_cycle:
			t = (k % layers_per_cycle)/max(layers_per_cycle - 1, 1)
		else:
			t = k/max(n_total - 1, 1)
		ax.fill_between(xf, hor_f[k + 1], hor_f[k], color=cm(t), lw=0)
	if line_color is not None:
		# boundaries of the layers (zero-thickness layers just overlap),
		# plus the base of the salt
		for k in range(n):
			ax.plot(xf, hor_f[k], color=line_color, lw=0.6)
		ax.plot(xf, base_f, color=line_color, lw=0.6)
	ax.set_xlim(xlim)
	ax.set_ylim(deep, shallow)               # depth increases downwards
	if set_aspect:
		ax.set_box_aspect(box)
	units = res.get("units", "dimensionless")
	ax.set_xlabel(f"distance ({units})")
	ax.set_ylabel(f"depth ({units})")
	if title:
		ax.set_title(title, loc="left")
	return ax


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def animate_run(res: dict, refine: int = 8, interval: int = 200,
				title: str = "", width: float = 13.0, ve: float = 0.5,
				**kwargs) -> animation.FuncAnimation:
	"""
	animate_run animates a drawl run, one frame per time step, within a fixed
	frame so that the section grows into view as the salt is withdrawn.

	USE: anim = animate_run(res, refine, interval, title, width, ve)

	res = dictionary returned by drawl or prograde
	refine = display upsampling factor, passed to plot_section: the horizons are
		drawn through a spline on refine times as many points. 1 gives the raw,
		angular model output. Cosmetic only; it does not change the model.
	interval = delay between frames, in milliseconds
	title = text prefixed to the frame label ("step i / n" for drawl,
		"day t / duration" for prograde)
	width = figure width, in inches
	ve = vertical exaggeration: 1 is true scale, and values below 1 give the
		wide, flat strips of Peel (2014)
	kwargs = further arguments passed on to plot_section
	"""
	n_steps = res["base_salt"].shape[0] - 1           # frames after the first
	deep = res["base_salt"][-1].max() + 0.5           # deepest extent
	shallow = _shallowest(res) - 0.3                  # shallowest
	# width of the section shown (a window, if plot_section gets an xlim)
	xlim = kwargs.get("xlim") or (res["x"].min(), res["x"].max())
	xspan = xlim[1] - xlim[0]
	box = (deep - shallow)*ve/xspan                   # axis height / width
	fig, ax = plt.subplots(figsize=(width, width*box + 1.4))

	def draw(i):
		ax.clear()
		# same scaling as a standalone plot_section, in a fixed frame
		plot_section(res, step=i, ax=ax, refine=refine, ve=ve,
					 ylim=(deep, shallow), **kwargs)
		ax.set_title(f"{title}{_frame_label(res, i)}", loc="left")

	anim = animation.FuncAnimation(fig, draw, frames=range(n_steps + 1),
								   interval=interval, blit=False)
	plt.close(fig)   # do not also show the final static frame
	return anim


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def animate_runs(runs: list, titles: list = None, interval: int = 200,
				 width: float = 13.0, ve: float = 0.35, refine: int = 8,
				 **kwargs) -> animation.FuncAnimation:
	"""
	animate_runs plays several drawl runs together, one per stacked panel, under
	a single time control, so their evolution can be compared side by side. The
	panels share common depth limits and are packed tightly to stay compact.

	USE: anim = animate_runs(runs, titles, interval, width, ve, refine)

	runs = list of runs, each a dictionary returned by drawl or prograde
	titles = optional list of panel labels, one per run
	interval = delay between frames, in milliseconds
	width = figure width, in inches
	ve = vertical exaggeration, which sets the height of each panel. Default 0.35.
	refine = display upsampling factor, passed to plot_section
	kwargs = passed on to plot_section (e.g. cmap, layers_per_cycle)

	NOTE: display it in a notebook with HTML(animate_runs(runs).to_jshtml());
		that embeds every frame, so leave such cells unexecuted when committing.
	"""
	m = len(runs)
	n = max(r["base_salt"].shape[0] - 1 for r in runs)
	if titles is None:
		titles = [""]*m
	xspan = runs[0]["x"].max() - runs[0]["x"].min()
	deep = max(r["base_salt"][-1].max() for r in runs) + 0.5
	shallow = min(_shallowest(r) for r in runs) - 0.3
	panel_h = width*(deep - shallow)/xspan*ve         # height of one panel
	fig, axes = plt.subplots(m, 1, sharex=True,
							 figsize=(width, panel_h*m + 0.7),
							 gridspec_kw={"hspace": 0.08})
	if m == 1:
		axes = [axes]
	fig.subplots_adjust(left=0.06, right=0.99, top=0.99, bottom=0.08)

	def draw(i):
		for j, (r, ax) in enumerate(zip(runs, axes)):
			ax.clear()
			steps_r = r["base_salt"].shape[0] - 1
			fi = min(i, steps_r)
			# fill the panel (no box aspect) so the stack stays compact
			plot_section(r, step=fi, ax=ax, refine=refine,
						 ylim=(deep, shallow), set_aspect=False, **kwargs)
			ax.set_ylabel("")
			ax.text(0.01, 0.93, f"{titles[j]}{_frame_label(r, fi)}",
					transform=ax.transAxes, va="top", fontsize=9,
					bbox={"fc": "white", "ec": "none", "alpha": 0.7, "pad": 1})
			if j < m - 1:
				ax.set_xlabel("")

	anim = animation.FuncAnimation(fig, draw, frames=range(n + 1),
								   interval=interval, blit=False)
	plt.close(fig)
	return anim
