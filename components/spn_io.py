import csv
import os
import pickle

from .spn import *

def print_place(place: Place):
    print("Place {}\n".format(place.label))
    print(" NTokens: {}\n".format(place.n_tokens))

def print_transition(transition: Transition):
    print("Transition {}\n".format(transition.label))
    if transition.t_type == "I":
        print(" Immediate transition\n")
        #print(" P:  {}\n".format(transition.dist_par1))
    elif transition.distribution == "DET":
        print(" Distribution: Deterministic")
        print(" delay:  {}\n".format(transition.dist_par1))
    elif transition.distribution == "EXP":
        print(" Distribution: Exponential")
        print(" lambda: {}\n".format(transition.dist_par1))
    elif transition.distribution == "NORM":
        print(" Distribtution: Normal/Uniform")
        print(" a:  {}".format(transition.dist_par1))
        print(" b:  {}\n".format(transition.dist_par2))

def print_input_arc(input_arc: InputArc):
    place = input_arc.from_place
    transition = input_arc.to_transition
    print(" Input arc from place {} to transition {}".format(place.label,transition.label))

def print_output_arc(output_arc: OutputArc):
    transition = output_arc.from_transition
    place = output_arc.to_place
    print(" Output arc from transition {} to place {}".format(transition.label,place.label))

def print_inhibitor_arc(inhibitor_arc: InhibitorArc):
    place = inhibitor_arc.from_place
    transition = inhibitor_arc.to_transition    
    print(" Inhibitor arc from place {} to transition {}".format(place.label,transition.label))

def print_petri_net(spn: SPN):
    
    for place in spn.places:
        print_place(place)

    transition:Transition
    for transition in spn.transitions:
        print_transition(transition)
        for input_arc in transition.input_arcs:
            print_input_arc(input_arc)
        for output_arc in transition.output_arcs:
            print_output_arc(output_arc)
        for inhibitor_arc in transition.inhibitor_arcs:
            print_inhibitor_arc(inhibitor_arc)
        print("\n")


def print_marking(spn: SPN, simulation_time):
    print("\n")
    print("Marking at time {}".format(round(simulation_time,2)))
    for place in spn.places:
        print("Place {}, #tokens: {}".format(place.label,place.n_tokens))

def print_state(spn: SPN, simulation_time):
    print("\n")
    print("State at time " + str(round(simulation_time,2)))
    place:Place
    for place in spn.places:
        print("Place " + place.label)
        print(" NTokens: " + str(place.n_tokens))
        print(" Last changed: " + str(round(place.time_changed,2)))
        print(" Total tokens: " + str(place.total_tokens))
        print(" Time not empty: " + str(round(place.time_non_empty,2)))
    
    transition:Transition
    for transition in spn.transitions:
        print("Transtion " + transition.label)
        if transition.enabled == True:
            print(" Enabled: True")
            print("     Enabled at: " + str(round(transition.enabled_at,2)))
            print("     Firing delay: " + str(round(transition.firing_delay,2)))
            print("     Firing time: " + str(round(transition.firing_time,2)))
            if transition.allow_reset == True:
                print("     Reset time: " + str(round(transition.reset_time,2)))
        else:
            print(" Enabled: False")

def print_statistics(spn: SPN, simulation_time):

    print("\nPetri Net Statistics: \n\n")
    transition:Transition
    for transition in spn.transitions:
        print("Transition {} :\n".format(transition.label))
        print(" Mean firing rate:    {}".format(transition.n_times_fired/simulation_time))
        print(" Number of firings:   {}".format(transition.n_times_fired))
        print(" P(Enabled):          {}\n".format(transition.time_enabled/simulation_time))
    
    place:Place
    for place in spn.places:
        print("Place {} :\n".format(place.label))
        #print(" P(Not Empty):        {}".format(place.time_non_empty/simulation_time))
        #print(" Mean #tokens:        {}".format(place.total_tokens/simulation_time))
        print(" Max #tokens:         {}".format(place.max_tokens))
        print(" Curr #tokens:        {}".format(place.n_tokens))    
        print(" Time non empty:      {}\n".format(place.time_non_empty))

def write_to_protocol(place, simulation_time, n_tokens):
    # Ensure the directory exists
    # Assuming the current directory is 'output/protocols' and you want to create a file in 'output/protocols'
    try:
        file_path = os.path.join(os.getcwd(), "../output/protocols/protocol.csv")

        # Since you are already in 'output/protocols', no need to navigate the directory structure
        with open(file_path, "a", newline="") as protocol:
            writer = csv.writer(protocol)
            writer.writerow([place, str(round(simulation_time,2)), str(n_tokens)])
    except:
        with open(os.getcwd() + "/output/protocols/protocol.csv", "a", newline="") as protocol:
            writer = csv.writer(protocol)
            writer.writerow([place, str(round(simulation_time,2)), str(n_tokens)])

def write_to_event_log(simulation_time, token_ids, place):
    # Ensure the directory exists
    # Assuming the current directory is 'output/protocols' and you want to create a file in 'output/protocols'
    try:
        file_path = os.path.join(os.getcwd(), "../output/event_logs/event_log.csv")

        # Since you are already in 'output/protocols', no need to navigate the directory structure
        with open(file_path, "a", newline="") as protocol:
            writer = csv.writer(protocol)
            writer.writerow([str(round(simulation_time,2)), str(token_ids), place])
    except:
        with open(os.getcwd() + "/output/event_logs/event_log.csv", "a", newline="") as event_log:
            writer = csv.writer(event_log)
            writer.writerow([str(round(simulation_time,2)), str(token_ids), place])


def export_spn(spn: SPN, name = "default_spn.pkl"):
    with open(os.getcwd() + "/output/models/" + name, 'wb') as spn_file:
        pickle.dump(spn, spn_file)

def import_spn(path):
    with open(path, 'rb') as spn_file:
        return pickle.load(spn_file)



def export_spn_pnml(spn: SPN, path: str, net_id: str = "spn_net", net_name: str | None = None, metadata: dict | None = None):
    """Export an SPN to a PNML-encoded XML file with stochastic metadata in toolspecific tags."""
    import json
    import xml.etree.ElementTree as ET
    from xml.dom import minidom

    def _safe_id(prefix: str, label: str, used: set[str]) -> str:
        import re
        base = re.sub(r"[^A-Za-z0-9_\-]", "_", f"{prefix}_{label}").strip("_") or prefix
        cand = base
        idx = 1
        while cand in used:
            idx += 1
            cand = f"{base}_{idx}"
        used.add(cand)
        return cand

    pnml = ET.Element("pnml")
    net = ET.SubElement(pnml, "net", {"id": str(net_id), "type": "http://www.pnml.org/version-2009/grammar/ptnet"})
    name_el = ET.SubElement(net, "name")
    ET.SubElement(name_el, "text").text = str(net_name or net_id)
    page = ET.SubElement(net, "page", {"id": "page_1"})

    used_ids: set[str] = set()
    place_ids = {}
    trans_ids = {}

    for place in spn.places:
        pid = _safe_id("p", place.label, used_ids)
        place_ids[place.label] = pid
        pel = ET.SubElement(page, "place", {"id": pid})
        pname = ET.SubElement(pel, "name")
        ET.SubElement(pname, "text").text = str(place.label)
        marking = ET.SubElement(pel, "initialMarking")
        ET.SubElement(marking, "text").text = str(int(getattr(place, "n_tokens", 0)))

    for transition in spn.transitions:
        tid = _safe_id("t", transition.label, used_ids)
        trans_ids[transition.label] = tid
        tel = ET.SubElement(page, "transition", {"id": tid})
        tname = ET.SubElement(tel, "name")
        ET.SubElement(tname, "text").text = str(transition.label)

        toolspecific = ET.SubElement(tel, "toolspecific", {"tool": "PySPN", "version": "1.0"})
        ET.SubElement(toolspecific, "transitionType").text = str(getattr(transition, "t_type", ""))
        if getattr(transition, "t_type", None) == "I":
            ET.SubElement(toolspecific, "weight").text = str(getattr(transition, "weight", 1.0))
        else:
            dist = getattr(transition, "distribution", None) or {}
            ET.SubElement(toolspecific, "distribution").text = json.dumps(dist)
            if getattr(transition, "time_unit", None) is not None:
                ET.SubElement(toolspecific, "timeUnit").text = str(transition.time_unit)

    arc_idx = 0

    def _add_arc(source: str, target: str, multiplicity: int = 1, arc_kind: str = "normal"):
        nonlocal arc_idx
        arc_idx += 1
        ael = ET.SubElement(page, "arc", {"id": f"arc_{arc_idx}", "source": source, "target": target})
        if int(multiplicity) != 1:
            ins = ET.SubElement(ael, "inscription")
            ET.SubElement(ins, "text").text = str(int(multiplicity))
        tools = ET.SubElement(ael, "toolspecific", {"tool": "PySPN", "version": "1.0"})
        ET.SubElement(tools, "arcType").text = str(arc_kind)
        ET.SubElement(tools, "multiplicity").text = str(int(multiplicity))

    for transition in spn.transitions:
        tid = trans_ids[transition.label]
        for arc in getattr(transition, "input_arcs", []):
            _add_arc(place_ids[arc.from_place.label], tid, getattr(arc, "multiplicity", 1), "input")
        for arc in getattr(transition, "output_arcs", []):
            _add_arc(tid, place_ids[arc.to_place.label], getattr(arc, "multiplicity", 1), "output")
        for arc in getattr(transition, "inhibitor_arcs", []):
            _add_arc(place_ids[arc.from_place.label], tid, getattr(arc, "multiplicity", 1), "inhibitor")

    if metadata is not None:
        meta = ET.SubElement(net, "toolspecific", {"tool": "PySPN", "version": "1.0"})
        ET.SubElement(meta, "metadata").text = json.dumps(metadata, ensure_ascii=False)

    rough = ET.tostring(pnml, encoding="utf-8")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ")
    with open(path, "w", encoding="utf-8") as f:
        f.write(pretty)
