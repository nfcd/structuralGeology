"""
compaction_fold.py: a 2D forward model of the compaction of sediments above a
planar normal fault, after Skuce (1996).

Functions:
	baldwin_butler -- porosity vs depth of shales (Baldwin & Butler, 1985)
	sclater_christie_shale -- porosity vs depth of shales (Sclater &
		Christie, 1980)
	sclater_christie_sandstone -- porosity vs depth of sandstones (Sclater &
		Christie, 1980)
	schmoker_halley -- porosity vs depth of carbonates (Schmoker & Halley,
		1982)
	porosity -- porosity vs depth of a mixed lithology
	compaction_fold -- run the model
	horizon_dips -- maximum basinward dip of the top of each unit
	fold_hinges -- synclinal and anticlinal hinges of the top of each unit
	plot_stage -- plot the section at one stage

Constants:
	LITHOLOGIES -- the compaction function of each pure lithology

The section is divided into vertical columns. Each column holds a rigid,
noncompactable basement and, above it, a stack of sediment intervals. The
model is run as a sequence of stages, and every stage is a sequence of four
operations: fault movement, general subsidence, deposition and compaction.
Compaction moves material vertically only (vertical simple shear), so it
folds the horizons above the step in the basement made by the fault.

The full references are in the docstring of compaction_fold.
"""
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt


# ---- compaction functions --------------------------------------------------
# The compaction functions of the appendix of Skuce (1996). Depth z is in km,
# porosity phi is a fraction.

def baldwin_butler(z):
	"""
	baldwin_butler returns the porosity of a shale at depth z (km), after
	Baldwin & Butler (1985):

		phi = 1 - (0.166*z)^0.1575

	which is their curve z = 6.02*(1 - phi)^6.35 solved for phi. As in
	Skuce (1996), phi is restricted to the range 0 - 0.45: shales have 45%
	porosity down to 135 m, and none below 6.02 km.
	"""
	z = np.maximum(np.asarray(z, dtype=float), 0.0)
	return np.clip(1.0 - (0.166*z)**0.1575, 0.0, 0.45)


def sclater_christie_shale(z):
	"""
	sclater_christie_shale returns the porosity of a shale at depth z (km),
	after Sclater & Christie (1980):

		phi = 0.63*exp(-0.51*z)

	The appendix of Skuce (1996) prints 0.520 for the decay constant; 0.51
	km^-1 is the value of Sclater & Christie (1980).
	"""
	return 0.63*np.exp(-0.51*np.maximum(np.asarray(z, dtype=float), 0.0))


def sclater_christie_sandstone(z):
	"""
	sclater_christie_sandstone returns the porosity of a sandstone at depth
	z (km), after Sclater & Christie (1980):

		phi = 0.49*exp(-0.27*z)
	"""
	return 0.49*np.exp(-0.27*np.maximum(np.asarray(z, dtype=float), 0.0))


def schmoker_halley(z):
	"""
	schmoker_halley returns the porosity of a carbonate at depth z (km),
	after Schmoker & Halley (1982):

		phi = 0.417*exp(-0.4*z)
	"""
	return 0.417*np.exp(-0.4*np.maximum(np.asarray(z, dtype=float), 0.0))


# The compaction function of each pure lithology. Skuce (1996) used
# Baldwin-Butler for the shales; "shale_sc" is the Sclater-Christie
# alternative discussed in Skuce (1996).
LITHOLOGIES = {"shale": baldwin_butler,
			   "shale_sc": sclater_christie_shale,
			   "sandstone": sclater_christie_sandstone,
			   "carbonate": schmoker_halley}


def porosity(z, composition: dict):
	"""
	porosity returns the porosity at depth z (km) of a mixed lithology.

	As in Skuce (1996), a mixed lithology compacts at a rate proportional
	to those of its pure lithologies: its porosity is the weighted mean of
	theirs,

		phi(z) = sum(w_i*phi_i(z)) / sum(w_i)

	USE: phi = porosity(z, composition)

	z = depth (km), a number or an array
	composition = dictionary {lithology: weight}. A lithology is a key of
		LITHOLOGIES or a function phi(z) of depth z in km. The weights need
		not add up to one. Example: {"shale": 0.5, "carbonate": 0.5}
	"""
	total = sum(composition.values())
	phi = 0.0
	for lith, weight in composition.items():
		law = LITHOLOGIES[lith] if isinstance(lith, str) else lith
		phi = phi + weight*law(z)
	return phi/total


TOLERANCE = 1e-6    # thicknesses and depths below this (m) are zero


@dataclass
class Interval:
	"""
	Interval is a sediment interval in a column: a piece of a unit, with a
	thickness (m) and a porosity that is uniform in the column. block tells
	the pieces of a unit apart across faults: bit k of block is set if the
	piece was in the hanging wall in fault movement k, so the pieces of a
	unit in one column always have different blocks.
	"""
	unit: str
	block: int
	thickness: float
	porosity: float


# The model geometry has a few independent controls; each one is a named,
# documented keyword argument.
# pylint: disable-next=too-many-arguments
def compaction_fold(stages: tuple,
					*,
					dip: float,
					cutoff: float,
					width: float,
					dx: float = 10.0) -> list:
	"""
	compaction_fold runs a 2D forward model of fault movement, sedimentation
	and compaction above a planar normal fault, after Skuce (1996).

	The section starts with the top of the basement at sea level (depth 0)
	and an incipient fault, dipping 'dip' degrees towards +x, that cuts the
	top of the basement at x = cutoff. The basement is rigid and does not
	compact. The section is divided into vertical columns 'dx' metres apart,
	and the model is run as a sequence of stages, each a sequence of the
	following operations:

	1. ("fault", throw): the hanging wall moves down the fault, parallel to
		it, by a vertical throw (m) and a heave throw/tan(dip). The fault is
		planar: in the basement it is the original fault, and in the
		sediments it is its upward continuation, which cuts every interval
		above it. The heave is rounded to a whole number of columns, and the
		throw adjusted to keep the movement parallel to the fault. Basement
		and sediments move as rigid blocks.
	2. ("subside", amount): footwall and hanging wall subside together by
		amount (m).
	3. ("deposit", unit, composition): sediment of a new unit fills every
		column up to sea level, with the porosity of its lithology at the
		surface, phi(0). Nothing is deposited above sea level and there is no
		erosion. composition is a dictionary {lithology: weight} (see
		porosity).
	4. ("compact",): every interval compacts to the porosity of its
		lithology, phi(z), at the depth of burial z of its top: the
		thickness of sediment directly above the interval in its column. As
		in GEOSEC, the software of Skuce (1996), the porosity of an interval
		is uniform in each column, so an interval does not compact under its
		own weight, and the top unit does not compact at all. Compaction
		loses pore space but keeps the volume of the grains, so the solid
		thickness h*(1 - phi) of every interval is conserved:

			h_new = h*(1 - phi)/(1 - phi_new)

		Porosity loss is permanent: an interval whose burial decreases (in
		the footwall, when the hanging wall moves away) does not expand.
		Compaction displaces material vertically (vertical simple shear).
		The intervals are compacted from the top down, so the burial of each
		one uses the compacted thickness of those above it, and the result
		is the compacted state for the present burial.

	USE: states = compaction_fold(stages, dip=dip, cutoff=cutoff,
								  width=width, dx=dx)
		All arguments after stages must be given by keyword.

	stages = sequence of stages, each a tuple of operations (see above). An
		empty tuple is a stage with no change, such as the pre-rift
		condition. Unit names must be unique. Example, a fault movement
		followed by the deposition of a shale, and then its burial under a
		sandstone and compaction:
			((("fault", 1000.0), ("deposit", "a", {"shale": 1.0})),
			 (("subside", 500.0), ("deposit", "b", {"sandstone": 1.0}),
			  ("compact",)))
	dip = dip of the fault (degrees)
	cutoff = x of the footwall cutoff of the top of the basement (m)
	width = width of the section (m). The left edge must lie in the
		footwall, beyond the reach of the fault in the sediments.
	dx = spacing of the columns (m). Default 10.

	RETURNS a list with the state of the model after each stage. Each state
	is a dictionary (see _snapshot), which plot_stage and horizon_dips read.

	References:
	Baldwin, B., Butler, C.O., 1985. Compaction curves. AAPG Bulletin 69,
	622-626.
	Sclater, J.G., Christie, P.A.F., 1980. Continental stretching: an
	explanation of the post-mid-Cretaceous subsidence of the central North
	Sea basin. Journal of Geophysical Research 85, 3711-3739.
	Schmoker, J.W., Halley, R.B., 1982. Carbonate porosity versus depth: a
	predictable relationship for south Florida. AAPG Bulletin 66,
	2561-2570.
	Skuce, A.G., 1996. Forward modelling of compaction above normal faults:
	an example from the Sirte Basin, Libya. In: Buchanan, P.G.,
	Nieuwland, D.A. (Eds.), Modern Developments in Structural
	Interpretation, Validation and Modelling. Geological Society Special
	Publication 99, 135-146.
	"""
	section = _Section(dip, cutoff, width, dx)
	states = []
	for stage in stages:
		for operation in stage:
			section.apply(operation)
		states.append(section.snapshot())
	return states


@dataclass
class _Fault:
	"""
	_Fault is the rigid basement and its planar fault: the fault dips 'dip'
	degrees towards +x and cuts the top of the footwall basement, at depth
	z_base, at x = cutoff. The hanging wall basement is 'throw' metres lower,
	so the fault cuts its top at x = cutoff + throw/tan(dip). count is the
	number of fault movements so far.
	"""
	dip: float
	cutoff: float
	z_base: float = 0.0
	throw: float = 0.0
	count: int = 0

	@property
	def tan_dip(self) -> float:
		"""tangent of the dip of the fault"""
		return float(np.tan(np.radians(self.dip)))

	def depth(self, x: np.ndarray) -> np.ndarray:
		"""
		depth returns the depth (m) of the planar fault at x: the fault plane
		in the basement and its upward continuation in the sediments
		(negative depths are above sea level).
		"""
		return self.z_base + (x - self.cutoff)*self.tan_dip

	def floor(self, x: np.ndarray) -> np.ndarray:
		"""
		floor returns the depth (m) of the top of the basement at x: the
		footwall basement left of the footwall cutoff, the fault plane
		between the two cutoffs, and the hanging wall basement right of the
		hanging wall cutoff.
		"""
		return self.z_base + np.clip((x - self.cutoff)*self.tan_dip,
									 0.0, self.throw)


class _Section:
	"""
	_Section is the state of the model: the basement and its fault, the
	sediment columns and the trace of the fault in the sediments.

	columns[i] is the list of intervals of column i, from the bottom up.
	The fault trace in the sediments is a set of material points, given by
	their column (trace_col) and depth (trace_z).
	"""

	def __init__(self, dip: float, cutoff: float, width: float, dx: float):
		self.x = np.arange(0.0, width + 0.5*dx, dx)
		self.fault = _Fault(dip, cutoff)
		self.units = {}            # unit name -> composition
		self.columns = [[] for _ in self.x]
		self.trace_col = np.zeros(0, dtype=int)
		self.trace_z = np.zeros(0)

	def apply(self, operation: tuple) -> None:
		"""
		apply runs one operation: ("fault", throw), ("subside", amount),
		("deposit", unit, composition) or ("compact",).
		"""
		kind, *args = operation
		if kind == "fault":
			self.slip(*args)
		elif kind == "subside":
			self.subside(*args)
		elif kind == "deposit":
			self.deposit(*args)
		elif kind == "compact":
			self.compact()
		else:
			raise ValueError(f"unknown operation: {kind}")

	def floor(self) -> np.ndarray:
		"""
		floor returns the depth (m) of the top of the basement in each column.
		"""
		return self.fault.floor(self.x)

	def subside(self, amount: float) -> None:
		"""
		subside lowers footwall and hanging wall by amount (m).
		"""
		self.fault.z_base += amount
		self.trace_z = self.trace_z + amount

	def slip(self, throw: float) -> None:
		"""
		slip moves the hanging wall down the fault by a vertical throw (m).

		Every column is split at the fault: the part above it is hanging
		wall, and moves n columns to the right and n*dx*tan(dip) down, with
		n = throw/(dx*tan(dip)) rounded; the part below it is footwall, and
		stays. The pieces that move are marked in their block with a new bit.
		"""
		dx = self.x[1] - self.x[0]
		n_cols = int(round(throw/(dx*self.fault.tan_dip)))
		throw = n_cols*dx*self.fault.tan_dip    # parallel to the fault
		mark = 1 << self.fault.count
		z_fault = self.fault.depth(self.x)
		floor = self.floor()
		surface = floor - np.array([_thickness(col) for col in self.columns])

		lower, upper = [], []
		for col, base, z_cut in zip(self.columns, floor, z_fault):
			below, above = _split(col, base, z_cut)
			lower.append(below)
			upper.append([Interval(iv.unit, iv.block | mark, iv.thickness,
								   iv.porosity) for iv in above])
		# the hanging wall arrives from n_cols columns to the left. The left
		# edge lies in the footwall, so nothing comes from beyond it
		self.columns = [lower[i] + (upper[i - n_cols] if i >= n_cols else [])
						for i in range(self.x.size)]

		self._move_trace(z_fault, surface, n_cols, throw)
		self.fault.throw += throw
		self.fault.count += 1

	def _move_trace(self, z_fault: np.ndarray, surface: np.ndarray,
					n_cols: int, throw: float) -> None:
		"""
		_move_trace updates the fault trace in the sediments during a fault
		movement of n_cols columns and a vertical throw (m). The points above
		the fault (z_fault, before the movement) move with the hanging wall,
		and new points are added on the footwall side of the fault, where it
		cuts the sediments: between the footwall cutoff and the surface
		before the movement.
		"""
		hanging = self.trace_z < z_fault[self.trace_col] - TOLERANCE
		self.trace_col = np.where(hanging, self.trace_col + n_cols,
								  self.trace_col)
		self.trace_z = np.where(hanging, self.trace_z + throw, self.trace_z)
		keep = self.trace_col < self.x.size     # beyond the right edge
		self.trace_col, self.trace_z = self.trace_col[keep], self.trace_z[keep]

		cut = (self.x <= self.fault.cutoff + TOLERANCE) & (z_fault > surface)
		cut_cols = np.nonzero(cut)[0]
		self.trace_col = np.concatenate((self.trace_col, cut_cols))
		self.trace_z = np.concatenate((self.trace_z, z_fault[cut_cols]))

	def deposit(self, unit: str, composition: dict) -> None:
		"""
		deposit fills every column below sea level with a new interval of
		unit, with the porosity of its lithology at the surface.
		"""
		if unit in self.units:
			raise ValueError(f"unit {unit} is deposited twice")
		self.units[unit] = composition
		phi0 = float(porosity(0.0, composition))
		for col, base in zip(self.columns, self.floor()):
			fill = base - _thickness(col)        # depth of the surface
			if fill > TOLERANCE:
				col.append(Interval(unit, 0, fill, phi0))

	def compact(self) -> None:
		"""
		compact compacts every column to the porosities of its present
		burial, from the top down. The points of the fault trace keep their
		relative position in the interval that holds them, so they move
		down with it.
		"""
		for i, (col, base) in enumerate(zip(self.columns, self.floor())):
			old = _boundaries(col, base)
			burial = 0.0
			for interval in reversed(col):
				phi = float(porosity(burial/1000.0, self.units[interval.unit]))
				if phi < interval.porosity:
					interval.thickness *= (1.0 - interval.porosity)/(1.0 - phi)
					interval.porosity = phi
				burial += interval.thickness
			new = _boundaries(col, base)
			# boundaries go up from the base, so reverse them for np.interp;
			# between boundaries the mapping is linear (uniform porosity)
			here = self.trace_col == i
			self.trace_z[here] = np.interp(self.trace_z[here], old[::-1],
										   new[::-1])

	def snapshot(self) -> dict:
		"""
		snapshot returns the present state of the model (see _snapshot).
		"""
		return _snapshot(self)


def _thickness(col: list) -> float:
	"""
	_thickness returns the total thickness (m) of the intervals of a column.
	"""
	return sum(interval.thickness for interval in col)


def _boundaries(col: list, base: float) -> np.ndarray:
	"""
	_boundaries returns the depths (m) of the boundaries of the intervals of
	a column, from its base (the top of the basement) up to its surface.
	"""
	thk = np.array([interval.thickness for interval in col])
	return base - np.concatenate(([0.0], np.cumsum(thk)))


def _split(col: list, base: float, z_cut: float) -> tuple:
	"""
	_split splits a column at depth z_cut (m) and returns its intervals
	below and above z_cut. An interval cut by z_cut is split in two pieces
	with the same porosity.
	"""
	below, above = [], []
	bottom = base
	for interval in col:
		top = bottom - interval.thickness
		if top >= z_cut - TOLERANCE:            # all below the cut
			below.append(interval)
		elif bottom <= z_cut + TOLERANCE:       # all above the cut
			above.append(interval)
		else:                                   # cut in two
			below.append(Interval(interval.unit, interval.block,
								  bottom - z_cut, interval.porosity))
			above.append(Interval(interval.unit, interval.block,
								  z_cut - top, interval.porosity))
		bottom = top
	return below, above


def _snapshot(section: _Section) -> dict:
	"""
	_snapshot returns the state of a section as a dictionary:
		"x": column positions (m).
		"floor": depth (m) of the top of the basement.
		"surface": depth (m) of the top of the sediments (or of the basement
			where there are none).
		"layers": dictionary {(unit, block): layer}, one layer per piece of a
			unit, where each layer is a dictionary of arrays "top", "base"
			(depths, m) and "porosity", NaN in the columns where the piece is
			absent.
		"units": list of the units in the order they were deposited.
		"fault": dictionary with the dip (degrees), the footwall cutoff
			("cutoff", m), the depth of the top of the footwall basement
			("z_base", m), the total throw ("throw", m) and the x of the
			hanging wall cutoff ("hw_cutoff", m).
		"trace": (x, z) of the points of the fault trace in the sediments,
			sorted by x, from the footwall cutoff up.
	Depths are positive downwards from sea level.
	"""
	n_cols = section.x.size
	floor = section.floor()
	layers = {}
	surface = floor.copy()
	for i, (col, base) in enumerate(zip(section.columns, floor)):
		bounds = _boundaries(col, base)
		surface[i] = bounds[-1]
		for k, interval in enumerate(col):
			if interval.thickness <= TOLERANCE:
				continue
			key = (interval.unit, interval.block)
			if key not in layers:
				layers[key] = {name: np.full(n_cols, np.nan)
							   for name in ("top", "base", "porosity")}
			layers[key]["top"][i] = bounds[k + 1]
			layers[key]["base"][i] = bounds[k]
			layers[key]["porosity"][i] = interval.porosity
	order = np.argsort(section.trace_col, kind="stable")
	fault = section.fault
	return {"x": section.x.copy(),
			"floor": floor,
			"surface": surface,
			"layers": layers,
			"units": list(section.units),
			"fault": {"dip": fault.dip,
					  "cutoff": fault.cutoff,
					  "z_base": fault.z_base,
					  "throw": fault.throw,
					  "hw_cutoff": fault.cutoff + fault.throw/fault.tan_dip},
			"trace": (section.x[section.trace_col[order]],
					  section.trace_z[order].copy())}


def horizon_dips(state: dict, x_min: float = None,
				 min_thickness: float = 1.0) -> dict:
	"""
	horizon_dips returns the maximum basinward dip (towards +x, the dip
	direction of the fault) of the top of each unit.

	USE: dips = horizon_dips(state, x_min, min_thickness)

	state = a state returned by compaction_fold
	x_min = only columns at x >= x_min are used. Default: the footwall
		cutoff, so the dips are those of the hanging wall above the step in
		the basement, and the tops of footwall units truncated by the fault
		are left out.
	min_thickness = only columns where the unit is thicker than this (m)
		are used, so the dips are not those of a pinch-out. Default 1.

	RETURNS a dictionary {unit: dip in degrees}. Units with no columns that
	meet the conditions are left out.
	"""
	x = state["x"]
	if x_min is None:
		x_min = state["fault"]["cutoff"]
	dips = {}
	for (unit, _), layer in state["layers"].items():
		top = np.where((x >= x_min)
					   & (layer["base"] - layer["top"] > min_thickness),
					   layer["top"], np.nan)
		# slope between neighbouring columns; NaN where either is excluded
		slope = np.diff(top)/np.diff(x)
		if np.all(np.isnan(slope)):
			continue
		dip = float(np.degrees(np.arctan(np.nanmax(slope))))
		dips[unit] = max(dip, dips.get(unit, -90.0))
	return dips


def fold_hinges(state: dict, x_min: float = None) -> dict:
	"""
	fold_hinges returns the x of the synclinal and anticlinal hinges of the
	top of each piece of a unit: the columns where its slope changes most.

	The slope of a top is d(depth)/dx, positive where it dips towards +x.
	At a synclinal hinge the dip towards +x decreases (the slope drops), and
	at an anticlinal hinge it increases.

	USE: hinges = fold_hinges(state, x_min)

	state = a state returned by compaction_fold
	x_min = only columns at x >= x_min are used. Default: the footwall
		cutoff (see horizon_dips).

	RETURNS a dictionary {(unit, block): (x_syncline, x_anticline)} (m).
	"""
	x = state["x"]
	if x_min is None:
		x_min = state["fault"]["cutoff"]
	hinges = {}
	for key, layer in state["layers"].items():
		top = np.where(x >= x_min, layer["top"], np.nan)
		bend = np.diff(top, 2)        # change of slope at x[1:-1]
		if np.all(np.isnan(bend)):
			continue
		hinges[key] = (float(x[1 + np.nanargmin(bend)]),
					   float(x[1 + np.nanargmax(bend)]))
	return hinges


# Plotting style: unit fills cycle through these colours, in the order the
# units were deposited.
UNIT_COLORS = ("#f2e3b3", "#cfe3c1", "#f5d0b5", "#c9dcef", "#e8cde6",
			   "#e0e0c2", "#cde9e6", "#f2c7c7")
BASEMENT_COLOR = "0.75"


# plot_stage has several independent display options; each one is a named,
# documented keyword argument with a sensible default.
# pylint: disable-next=too-many-arguments,too-many-locals
def plot_stage(state: dict, ax=None, *,
			   previous: dict = None,
			   depth: float = None,
			   title: str = None,
			   colors: tuple = UNIT_COLORS,
			   labels: bool = True):
	"""
	plot_stage plots the section at one stage of a compaction_fold run, at
	true scale.

	USE: ax = plot_stage(state, ax, previous=previous, depth=depth,
						 title=title, colors=colors, labels=labels)

	state = a state returned by compaction_fold
	ax = matplotlib axes to plot on. Default: a new figure.
	previous = optional state to overlay as dotted lines: the tops of its
		units. Skuce (1996, Fig. 5) shows this way the horizons before each
		compaction stage. Default None.
	depth = depth (m) of the bottom of the plot. Default: the width of the
		section.
	title = optional title. Default None.
	colors = fill colours of the units, cycled in the order they were
		deposited. Default UNIT_COLORS.
	labels = if True (default), label the units at the edges of the section.

	RETURNS the axes.
	"""
	if ax is None:
		_, ax = plt.subplots(figsize=(5, 6))
	x = state["x"]
	if depth is None:
		depth = x[-1] - x[0]
	fault = state["fault"]

	# basement and fault in the basement, from the footwall cutoff down
	ax.fill_between(x, state["floor"], depth, color=BASEMENT_COLOR, lw=0)
	ax.plot(x, state["floor"], color="k", lw=1.2)
	x_bottom = fault["cutoff"] + ((depth - fault["z_base"])
								  /np.tan(np.radians(fault["dip"])))
	ax.plot([fault["cutoff"], x_bottom], [fault["z_base"], depth],
			color="k", lw=1.2)

	# units: coloured fills with their tops as lines
	color_of = {unit: colors[k % len(colors)]
				for k, unit in enumerate(state["units"])}
	for (unit, _), layer in state["layers"].items():
		present = ~np.isnan(layer["top"])
		ax.fill_between(x, layer["top"], layer["base"], where=present,
						color=color_of[unit], lw=0)
		ax.plot(x, layer["top"], color="k", lw=0.8)
		if labels:
			_label(ax, x, layer, unit)

	# fault in the sediments
	ax.plot(*state["trace"], color="k", lw=1.2)

	# tops of the units before this stage, dotted
	if previous is not None:
		for layer in previous["layers"].values():
			ax.plot(previous["x"], layer["top"], color="k", lw=0.8, ls=":")

	ax.set_xlim(x[0], x[-1])
	ax.set_ylim(depth, min(0.0, np.nanmin(state["surface"])))
	ax.set_aspect("equal")
	ax.set_xlabel("distance (m)")
	ax.set_ylabel("depth (m)")
	if title is not None:
		ax.set_title(title, fontsize=9)
	return ax


def _label(ax, x: np.ndarray, layer: dict, unit: str) -> None:
	"""
	_label writes the name of a unit at the left and right edges of the
	section, where the unit reaches them and is thick enough to hold it.
	"""
	min_thickness = 0.02*(x[-1] - x[0])
	thickness = layer["base"] - layer["top"]
	for i, align in ((0, "left"), (-1, "right")):
		if thickness[i] > min_thickness:
			x_text = x[i] + (0.02 if i == 0 else -0.02)*(x[-1] - x[0])
			ax.text(x_text, 0.5*(layer["top"][i] + layer["base"][i]), unit,
					ha=align, va="center", fontsize=8, clip_on=True)
