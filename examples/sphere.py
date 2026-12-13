"""Solve a synthetic free-ended homopolymer beside an erfc interface."""
from scft_radial_morph import solve_many


if __name__ == "__main__":
    cases = [{
        "case_id": "sphere", "radius_nm": 16., "erfc_width_nm": .6,
        "link_count": 14, "link_rms_nm": 1.4, "train_J": 1.,
        "dr_nm": .1, "midpoint_step_nm": .1, "first_midpoint_nm": -2.95,
        "last_midpoint_nm": 5.95, "exterior_extent_nm": 16.,
    }]
    solved = solve_many(cases, backend="numpy", precision="float64")
    exchange = solved.to_radial_v1()
    print(exchange["case_ids"], exchange["phi"].shape, solved.cases[0].solution.residual)
