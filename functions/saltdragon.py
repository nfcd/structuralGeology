import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation


def saltdragon(base_salt: np.ndarray,
			   top_salt: float,
			   n_steps: int = 20,
			   aggradation: float = 0.1,
			   prekin_thickness: float = 3.0,
			   translation: int = 1,
			   drag: float = 0.5,
			   shear: float = 0.0,
			   salt_paths: bool = False) -> list:
	"""
	saltdragon simulates the growth of salt-detached ramp-syncline basins (RSBs)
	with a simple 2D forward model, after the SaltDragon model of Peel used in
	Pichel et al. (2018).

	A rigid, irregular pre-salt (base of salt) is overlain by a salt layer with
	an initially flat top, and by a translating overburden. The overburden is
	offset downdip by a fixed number of grid cells per time step; this drags the
	salt by layer-parallel (Couette) shear. Because the salt is thicker where
	the base-salt is deeper, the dragged salt flux varies across base-salt
	ramps, so the salt thins (subsidence) or thickens (uplift) locally. The
	overburden deforms by vertical shear to stay welded to the top of the salt
	(it bends but neither stretches nor shortens), and new sediment is deposited
	to fill the space beneath a planar depositional surface that rises at a
	constant aggradation rate. Repeating this grows ramp-syncline basins above
	the base-salt ramps.

	The model is 2D and non-dimensional (scale independent), as in Pichel et al.
	(2018); all lengths are relative grid-cell numbers. Elevations increase
	upwards, and the cover translates in the +x (downdip) direction.

	USE: frames = saltdragon(base_salt, top_salt, n_steps, aggradation,
							 prekin_thickness, translation, drag, shear)

	base_salt = 1 x npx array with the (fixed) elevation of the base of the
		salt at each grid cell, i.e. the base-salt relief (ramps, steps).
	top_salt = elevation of the initial, flat top of the salt. The initial salt
		thickness is top_salt - base_salt and must be >= 0 at every cell.
	n_steps = number of translation increments (time steps). Default 20.
	aggradation = rise of the planar depositional surface per time step (the
		rate A of Pichel et al., 2018). Default 0.1.
	prekin_thickness = thickness of the tabular pre-kinematic overburden
		present before translation. Default 3.0.
	translation = number of grid cells the cover is offset downdip per time
		step (the translation rate T). Default 1.
	drag = Couette drag coefficient: the salt thickness is advected downdip by
		drag*translation cells per step. For layer-parallel (Couette) shear the
		depth-averaged salt velocity is half the cover velocity, so drag = 0.5
		(default) reproduces the salt-conservation budget of the Pichel et al.
		(2018) models exactly (the salt flowing in updip and out downdip changes
		the total salt by 0.5*(H_updip - H_downdip) per step).
	shear = extra lateral smoothing of the salt thickness per step. Default 0.0:
		the half-cell advection is already an averaging scheme, so no extra
		smoothing is needed; raise it only to diffuse the salt further.
	salt_paths = if True, passive markers are seeded in the salt and advected by
		the Couette velocity field (the top of salt moves at the cover speed,
		the base stays fixed), so their trajectories show how the salt flows.
		The paths are stored in each frame under the key "salt_paths" and drawn
		by plot_section. Default False.

	RETURNS a list of length n_steps+1; entry i is the model state after i time
	steps (entry 0 is the initial state), as a dictionary:
		"x": 1 x npx array of grid-cell x coordinates.
		"base_salt": 1 x npx array, elevation of the base of the salt (fixed).
		"salt_thickness": 1 x npx array, salt thickness (0 marks a weld).
		"top_salt": 1 x npx array, elevation of the top of the salt.
		"layers": (n+1) x npx array of overburden layer thicknesses, oldest
			first: row 0 is the pre-kinematic layer and rows 1..n are the
			syn-kinematic layers deposited so far. Stack them on top_salt to get
			the stratigraphy (see horizons_saltdragon).

	NOTE: this is a first-order kinematic model. It reproduces the salt-drag and
		translation mechanisms of RSBs but, lacking Peel's original spreadsheet,
		is calibrated against the published model frames: drag = 0.5 is fixed by
		their salt budget, and the remaining mismatch is the coupling between
		salt drag and the evolving top-salt relief, which this model captures
		only approximately.

	Reference:
	Pichel, L.M., Peel, F., Jackson, C.A.-L., Huuse, M., 2018. Geometry and
	kinematics of salt-detached ramp syncline basins. Journal of Structural
	Geology 115, 208-230. https://doi.org/10.1016/j.jsg.2018.07.016
	"""
	base_salt = np.asarray(base_salt, dtype=float).ravel()
	npx = base_salt.size
	salt_thk = np.full(npx, float(top_salt)) - base_salt
	if np.any(salt_thk < 0.0):
		raise ValueError("top_salt must be >= base_salt at every cell "
						 "(salt thickness cannot be negative)")

	# overburden as a stack of layer thicknesses; row 0 = pre-kinematic layer
	layers = np.full((1, npx), float(prekin_thickness))
	# planar depositional surface, initially at the top of the pre-kinematic
	depo = float(top_salt) + float(prekin_thickness)

	# passive salt markers (optional): fractional height mf is preserved by the
	# shear, the horizontal position mx advances at the local Couette velocity.
	if salt_paths:
		mx, mf = _seed_markers(npx)
		positions = [_marker_xy(mx, mf, base_salt, salt_thk)]

	frames = [_state(base_salt, salt_thk.copy(), layers.copy())]
	if salt_paths:
		frames[0]["salt_paths"] = np.array(positions)

	for _ in range(n_steps):
		# 1. drag the salt: the translating cover shears the salt downdip by
		#    'drag*translation' cells and spreads it laterally by 'shear'. The
		#    updip edge supplies salt at its regional thickness (inflow).
		salt_thk = _drag_salt(salt_thk, drag*translation, shear)
		top = base_salt + salt_thk

		# 2. translate the cover downdip; the updip edge supplies undeformed
		#    regional stratigraphy (pre-kinematic + one aggradation increment
		#    per syn-kinematic layer).
		layers = np.roll(layers, translation, axis=1)
		layers[0, :translation] = prekin_thickness
		layers[1:, :translation] = aggradation

		# 3. weld the cover onto the new top of salt and find its top surface
		cover_top = top + layers.sum(axis=0)

		# 4. deposit up to the risen planar surface (no erosion where the cover
		#    stands above it)
		depo += aggradation
		new_layer = np.maximum(depo - cover_top, 0.0)
		layers = np.vstack((layers, new_layer))

		# 5. advance the salt markers: horizontal step = translation * fractional
		#    height (Couette), elevation follows the salt geometry.
		if salt_paths:
			mx = mx + translation*mf
			positions.append(_marker_xy(mx, mf, base_salt, salt_thk))

		frame = _state(base_salt, salt_thk.copy(), layers.copy())
		if salt_paths:
			frame["salt_paths"] = np.array(positions)
		frames.append(frame)

	return frames


def _seed_markers(npx: int) -> tuple:
	"""
	_seed_markers places passive salt markers as vertical lines at several
	updip-to-mid columns, each spanning a range of fractional heights within the
	salt. Returns the marker x positions and fractional heights.
	"""
	cols = np.arange(3.0, 0.7*npx, 6.0)
	fracs = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
	return np.repeat(cols, fracs.size), np.tile(fracs, cols.size)


def _marker_xy(mx: np.ndarray, mf: np.ndarray, base_salt: np.ndarray,
			   salt_thk: np.ndarray) -> np.ndarray:
	"""
	_marker_xy returns the (x, elevation) of each salt marker: the elevation is
	the base of salt plus the fractional height times the local salt thickness.
	Markers that have translated off the downdip edge are set to NaN.
	"""
	x = np.arange(base_salt.size)
	y = np.interp(mx, x, base_salt) + mf*np.interp(mx, x, salt_thk)
	y = np.where(mx > base_salt.size - 1, np.nan, y)
	return np.column_stack((mx, y))


def _state(base_salt: np.ndarray, salt_thk: np.ndarray,
		   layers: np.ndarray) -> dict:
	"""Package one time step of a saltdragon run into a dictionary."""
	return {"x": np.arange(base_salt.size, dtype=float),
			"base_salt": base_salt,
			"salt_thickness": salt_thk,
			"top_salt": base_salt + salt_thk,
			"layers": layers}


def _drag_salt(salt_thk: np.ndarray, shift: float, shear: float) -> np.ndarray:
	"""
	_drag_salt advects the salt thickness downdip by 'shift' grid cells (by
	linear interpolation, so a fractional shift is an averaging scheme) and then
	applies one optional pass of [shear, 1-2*shear, shear] lateral smoothing. The
	updip edge is held at its value (salt inflow) and the downdip edge is free
	(outflow), so the salt is not globally conserved. For shift = 0.5 this is the
	conservative upwind Couette scheme H_i <- (H_i + H_{i-1})/2, which matches
	the salt budget of the Pichel et al. (2018) models.
	"""
	n = salt_thk.size
	x = np.arange(n)
	# advect by interpolating the profile shifted 'shift' cells downdip
	advected = np.interp(x - shift, x, salt_thk, left=salt_thk[0],
						 right=salt_thk[-1])
	# lateral shear smoothing (edge-preserving)
	pad = np.pad(advected, 1, mode="edge")
	return shear*pad[:-2] + (1.0 - 2.0*shear)*pad[1:-1] + shear*pad[2:]


def horizons_saltdragon(frame: dict) -> np.ndarray:
	"""
	horizons_saltdragon returns the elevations of every stratigraphic interface
	of a saltdragon frame, from the base of the salt (row 0) upward: base of
	salt, top of salt, top of the pre-kinematic layer, then the top of each
	syn-kinematic layer.

	USE: hor = horizons_saltdragon(frame)

	frame = one dictionary from the list returned by saltdragon.
	"""
	base = frame["base_salt"]
	stack = np.vstack((frame["salt_thickness"], frame["layers"]))
	return base + np.vstack((np.zeros_like(base), np.cumsum(stack, axis=0)))


def plot_section(frame: dict, ax=None, salt_color: str = "#05b0f0",
			   syn_colors: tuple = ("yellow", "0.6"), title: str = "",
			   show_paths: bool = True, ve: float = 0.7, ylim: tuple = None,
			   width: float = 12.0, set_aspect: bool = True):
	"""
	plot_section draws one SaltDragon section in the style of Pichel et al.
	(2018): rigid pre-salt (grey) below the base of salt, salt (blue), the
	pre-kinematic overburden (khaki), and the syn-kinematic layers in
	alternating colours so onlap and expansion of the ramp-syncline basins are
	visible.

	USE: ax = plot_section(frame, ax, salt_color, syn_colors, title, show_paths,
						   ve, ylim, width, set_aspect)

	frame = one state dictionary from saltdragon
	ax = axis handle; a new figure is created if None
	salt_color = colour of the salt
	syn_colors = the two alternating colours of the syn-kinematic layers
	title = axis title
	show_paths = if True and the run was made with salt_paths=True, overlay the
		salt particle trajectories and their current positions.
	ve = vertical exaggeration; the same value is used by animate_run, so a
		single section and an animation frame are drawn at the same scale.
	ylim = (bottom, top) elevation limits; if None they are taken from the frame.
	width = width, in inches, of the figure created when ax is None.
	set_aspect = if True, fix the box aspect from 've' so the scale is exact;
		set False to let the section fill a supplied axis (e.g. in a grid).
	"""
	x = frame["x"]
	hor = horizons_saltdragon(frame)          # base, top_salt, top_prekin, syn...
	base = frame["base_salt"]
	xspan = x.max() - x.min()
	ymin = base.min() - 2.0 if ylim is None else ylim[0]
	ymax = hor[-1].max() + 1.0 if ylim is None else ylim[1]
	box = (ymax - ymin)*ve/xspan
	if ax is None:
		_, ax = plt.subplots(figsize=(width, width*box + 1.0))
	ax.fill_between(x, ymin, hor[0], color="0.8")            # rigid pre-salt
	ax.fill_between(x, hor[0], hor[1], color=salt_color)      # salt
	ax.fill_between(x, hor[1], hor[2], color="#748c41")         # pre-kinematic
	for k in range(2, hor.shape[0] - 1):                      # syn-kinematic
		ax.fill_between(x, hor[k], hor[k + 1], color=syn_colors[k % 2], lw=0)
	if show_paths and frame.get("salt_paths") is not None:
		paths = frame["salt_paths"]                          # (steps, markers, 2)
		ax.plot(paths[:, :, 0], paths[:, :, 1], "k", lw=0.6) # trajectories
		ax.plot(paths[-1, :, 0], paths[-1, :, 1], "k.", ms=3)  # current positions
	ax.set_xlim(x.min(), x.max())
	ax.set_ylim(ymin, ymax)
	if set_aspect:
		ax.set_box_aspect(box)
	ax.set_xlabel("distance (cells)")
	ax.set_ylabel("elevation")
	if title:
		ax.set_title(title, loc="left")
	return ax


def animate_run(frames: list, interval: int = 250, title: str = "",
			width: float = 12.0, ve: float = 0.7,
			**kwargs) -> animation.FuncAnimation:
	"""
	animate_run plays a SaltDragon run, one frame per time step, within a fixed
	frame so the ramp-syncline basins grow into view as the cover translates.

	USE: anim = animate_run(frames, interval, title, width, ve)

	frames = list of states from saltdragon
	interval = delay between frames, in milliseconds
	title = text prefixed to the "step i / n" label
	width = figure width, in inches
	ve = vertical exaggeration (< 1 flattens the section)
	kwargs = passed on to plot_section

	NOTE: display it in a notebook with HTML(animate_run(frames).to_jshtml());
		that embeds every frame, so leave such cells unexecuted when committing.
	"""
	ymax = max(horizons_saltdragon(f)[-1].max() for f in frames) + 1.0
	ymin = min(f["base_salt"].min() for f in frames) - 2.0
	xspan = frames[0]["x"].max() - frames[0]["x"].min()
	box = (ymax - ymin)*ve/xspan
	fig, ax = plt.subplots(figsize=(width, width*box + 1.0))
	n = len(frames) - 1

	def draw(i):
		ax.clear()
		# same scaling as a standalone plot_section, in a fixed frame
		plot_section(frames[i], ax=ax, ve=ve, ylim=(ymin, ymax), **kwargs)
		ax.set_title(f"{title}step {i} / {n}", loc="left")

	anim = animation.FuncAnimation(fig, draw, frames=range(len(frames)),
								   interval=interval, blit=False)
	plt.close(fig)
	return anim


def animate_runs(runs: list, titles: list = None, interval: int = 250,
				 width: float = 12.0, ve: float = 0.6,
				 **kwargs) -> animation.FuncAnimation:
	"""
	animate_runs plays several SaltDragon runs together, one per stacked panel,
	under a single time control, so their evolution can be compared side by side.
	The panels share common limits and are packed tightly to keep the figure
	compact.

	USE: anim = animate_runs(runs, titles, interval, width, ve)

	runs = list of runs, each a list of states from saltdragon
	titles = optional list of panel labels, one per run
	interval = delay between frames, in milliseconds
	width = figure width, in inches
	ve = vertical exaggeration, which sets the height of each panel (< 1
		flattens). Default 0.6.
	kwargs = passed on to plot_section (e.g. show_paths)

	NOTE: display it in a notebook with HTML(animate_runs(runs).to_jshtml());
		that embeds every frame, so leave such cells unexecuted when committing.
	"""
	m = len(runs)
	n = max(len(r) for r in runs)
	if titles is None:
		titles = [""]*m
	xspan = runs[0][0]["x"].max() - runs[0][0]["x"].min()
	ymax = max(horizons_saltdragon(f)[-1].max() for r in runs for f in r) + 0.5
	ymin = min(f["base_salt"].min() for r in runs for f in r) - 1.0
	panel_h = width*(ymax - ymin)/xspan*ve            # height of one panel
	fig, axes = plt.subplots(m, 1, sharex=True,
							 figsize=(width, panel_h*m + 0.7),
							 gridspec_kw={"hspace": 0.08})
	if m == 1:
		axes = [axes]
	fig.subplots_adjust(left=0.06, right=0.99, top=0.99, bottom=0.07)

	def draw(i):
		for j, (r, ax) in enumerate(zip(runs, axes)):
			ax.clear()
			fi = min(i, len(r) - 1)
			# fill the panel (no box aspect) so the stack stays compact
			plot_section(r[fi], ax=ax, ylim=(ymin, ymax), set_aspect=False,
						 **kwargs)
			ax.set_ylabel("")
			ax.text(0.01, 0.93, f"{titles[j]}step {fi} / {len(r) - 1}",
					transform=ax.transAxes, va="top", fontsize=9,
					bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
			if j < m - 1:
				ax.set_xlabel("")

	anim = animation.FuncAnimation(fig, draw, frames=range(n),
								   interval=interval, blit=False)
	plt.close(fig)
	return anim
