"""Unit conversions of the dataset builders (pure numbers, no ASE)."""

#: eV per kcal/mol (``ase.units.kcal / ase.units.mol``)
KCAL_MOL_TO_EV = 0.0433641153087705
#: eV per kJ/mol (thermochemical calorie, 1 kcal = 4.184 kJ)
KJ_MOL_TO_EV = KCAL_MOL_TO_EV / 4.184
#: Angstrom per Bohr (CODATA 2018)
BOHR_TO_ANGSTROM = 0.529177210903
#: eV per Hartree (CODATA 2018)
HARTREE_TO_EV = 27.211386245988
#: Debye per e Angstrom (CODATA 2018: 1 D = 0.20819434 e Angstrom)
E_ANGSTROM_TO_DEBYE = 4.803204544
