"""Replay only original V11/V12 fixture states absent from the accepted export."""
import argparse
from pathlib import Path

import numpy as np

import adapters as a  # Existing A0-R1.0 diagnostic adapters.
from step10_cases import native
from step10d_cases import interrupted_bridge
from test_step10d_interrupted import DIRECTIONAL
from openpnm_project.diagnostics.reduced_step10 import continue_retraction_once
from openpnm_project.diagnostics.reduced_step10e import write_json
from pnm_visualization.reconstruction_data import SOURCE,digest,read


def fixture(inputs,root):
    g = inputs["network"]
    return {**a.definition(inputs,root),"coords_m":g.coords,"pore_diameter_m":g["pore.diameter"]}


def capture(inputs,root):
    state,_,rate = a.refresh(inputs,root)
    return a.snapshot(inputs,state,rate)


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    v11,v12 = (SOURCE/name for name in ("V11.json","V12.json"))
    original = read(v11)["evidence"]
    i,r,drainage = native()
    trial = continue_retraction_once(i,r,drainage=drainage)
    assert trial["status"]=="accepted"
    split = trial["checkpoint"]
    assert split["transition"]["lineage"]==original["terminal_split"]["known_terminal_split"]
    split_data = dict(fixture=fixture(i,r),before=capture(i,r),after=capture(i,split))
    i,r = interrupted_bridge(loop=True)
    pivot_trial = a.signed_step(i,r,drainage=DIRECTIONAL)
    assert pivot_trial["status"]=="accepted"
    pivot = pivot_trial["checkpoint"]
    end_trial = a.signed_step(i,pivot,drainage=DIRECTIONAL)
    assert end_trial["status"]=="accepted"
    end = end_trial["checkpoint"]
    np.testing.assert_array_equal([x["state"]["throat.liquid_volume"][2] for x in (pivot,end)],
        original["alternate_loop"]["native_partial_then_terminal_volumes_m3"])
    write_json(output/"v11_spatial_replay.json",{"split":split_data,
        "loop":{"fixture":fixture(i,r),"pivot":capture(i,pivot),"after":capture(i,end)},
        "original_sha256":digest(v11),"checks":["terminal split lineage","alternate-loop partial and end throat volumes"]})
    reference = read(v12)["evidence"]["forced_loop"]["native_loop_rewet"]
    humid = {**i,"boundary":{**i["boundary"],"channel_log_xb":reference["controlled_channel_xb"]},
             "provenance":{**i["provenance"],"controlled_rewet":True}}
    continued = pivot
    states = []
    for row in reference["steps"]:
        attempt = a.signed_step(humid,continued,drainage=DIRECTIONAL)
        assert attempt["status"]=="accepted"
        continued = attempt["checkpoint"]
        state = continued["state"]
        assert state["throat.liquid_volume"][2]==row["volume_m3"]
        assert state["throat.endpoint_contact"][2].tolist()==row["flags"]
        states.append(capture(humid,continued))
    write_json(output/"v12_spatial_replay.json",{"fixture":fixture(humid,r),
        "pivot":capture(i,pivot),"rewet":states,"original_sha256":digest(v12),
        "checks":["forced rewet throat volume and endpoint flags against each original event"],
        "pivot_boundary":i["boundary"],"rewet_boundary":humid["boundary"]})
    print("V11 split/loop and V12 imposed rewet match original published numerical evidence.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,required=True)
    run(cli.parse_args().output)
