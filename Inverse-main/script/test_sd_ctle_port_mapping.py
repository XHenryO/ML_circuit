"""Preflight regressions for explicitly mapped SD-CTLE external nodes."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sd_ctle_five as ctle


class PortMappingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = self.root / "toplevel.scs"
        self.model.write_text("model fixture\n", encoding="utf-8")
        self.old_model = ctle.CFG["model_include"]
        ctle.CFG["model_include"] = str(self.model)
        self.addCleanup(lambda: ctle.CFG.__setitem__("model_include", self.old_model))

    def netlist(self, supply, ports=None):
        ports = ports or dict(in_p="inp", in_n="inn", out_p="outp", out_n="outn")
        inp, inn, outp, outn = (
            ports[key] for key in ("in_p", "in_n", "out_p", "out_n"))
        source = self.root / "input.scs"
        source.write_text("\n".join((
            "simulator lang=spectre",
            "global 0 " + supply,
            'include "%s" section=top_tt' % self.model,
            "parameters W=1u L=30n RL=300 Rs=100 CS=50f ibias=1m "
            "Vin=500m Vdc=500m Vdd=900m CL=40f",
            "V0 (%s 0) vsource dc=Vdd type=dc" % supply,
            "Qleft (%s %s sourceLeft sourceLeft) nmos_rf_ulvt_nw "
            "multi=1 lr=L nr=8 wr=W" % (outp, inp),
            "Qright (%s %s sourceRight sourceRight) nmos_rf_ulvt_nw "
            "multi=1 lr=L nr=8 wr=W" % (outn, inn),
            "VinPlus (%s 0) vsource dc=Vin" % inp,
            "VinMinus (%s 0) vsource dc=Vin" % inn,
            "Ileft (sourceLeft 0) isource dc=ibias",
            "Iright (sourceRight 0) isource dc=ibias",
            "Rleft (%s %s) resistor r=RL" % (supply, outp),
            "Rright (%s %s) resistor r=RL" % (supply, outn),
            "Cleft (%s 0) capacitor c=CL" % outp,
            "Cright (%s 0) capacitor c=CL" % outn,
            "Rsource (sourceLeft sourceRight) resistor r=Rs",
            "Csource (sourceLeft sourceRight) capacitor c=CS",
            "",
        )), encoding="utf-8")
        return source

    def preflight(self, source, explicit=None):
        topology = copy.deepcopy(ctle.SPEC["topology"])
        with patch.dict(os.environ, explicit or {}, clear=False):
            lines, parameters, _ = ctle.prepare_netlist(source, topology)
        return topology, ctle.render(lines, parameters, ctle.candidate(1), topology)

    def test_vdd_and_global_vdd_bang(self):
        for supply in ("vdd", "vdd!"):
            with self.subTest(supply=supply):
                source = self.netlist(supply)
                original = source.read_bytes()
                topology, rendered = self.preflight(source)
                self.assertEqual(topology["nodes"]["vdd"], supply)
                self.assertEqual(topology["sources"]["supply"], "V0")
                self.assertEqual(topology["ports"],
                                 dict(in_p="inp", in_n="inn",
                                      out_p="outp", out_n="outn"))
                self.assertEqual(ctle.ocean_mapping(topology)["nodes"]["vdd_v"],
                                 supply)
                self.assertIn('list("vdd_v" "%s")' % supply,
                              ctle.ocean_mapping_text(topology))
                self.assertIn("global 0 " + supply, rendered)
                self.assertIn("V0 (%s 0) vsource" % supply, rendered)
                self.assertIn("save " + supply.replace("!", r"\!"), rendered)
                self.assertEqual(source.read_bytes(), original)

    def test_other_physical_port_names_use_explicit_mapping(self):
        ports = dict(in_p="leftInput", in_n="rightInput",
                     out_p="leftOutput", out_n="rightOutput")
        source = self.netlist("vdd!", ports)
        topology = copy.deepcopy(ctle.SPEC["topology"])
        topology["port_aliases"].update(
            {key: [value] for key, value in ports.items()})
        lines, parameters, _ = ctle.prepare_netlist(source, topology)
        self.assertEqual(topology["ports"], ports)
        self.assertEqual(ctle.ocean_mapping(topology)["ports"],
                         list(ports.values()))
        self.assertIn("leftInput",
                      ctle.render(lines, parameters, ctle.candidate(2), topology))

    def test_declared_legacy_sd_aliases_reach_ocean_mapping(self):
        ports = dict(in_p="net3", in_n="net4",
                     out_p="Vout+", out_n="Vout-")
        source = self.netlist("vdd!", ports)
        topology, rendered = self.preflight(source)
        self.assertEqual(topology["ports"], ports)
        self.assertEqual(topology["nodes"]["vdd"], "vdd!")
        self.assertEqual(ctle.ocean_mapping(topology)["ports"],
                         ["net3", "net4", "Vout+", "Vout-"])
        self.assertIn('ctlePorts=list("net3" "net4" "Vout+" "Vout-")',
                      ctle.ocean_mapping_text(topology))
        self.assertIn("Vout\\+", rendered)

    def test_supply_connection_and_ambiguous_aliases_are_rejected(self):
        source = self.netlist("vdd!")
        topology = copy.deepcopy(ctle.SPEC["topology"])
        topology["port_aliases"]["vdd"] = ["vdd"]
        with self.assertRaisesRegex(ValueError, "PORT_MAPPING"):
            ctle.prepare_netlist(source, topology)

        source.write_text(
            source.read_text(encoding="utf-8")
            + "Vextra (vdd 0) vsource dc=Vdd type=dc\n", encoding="utf-8")
        topology = copy.deepcopy(ctle.SPEC["topology"])
        with self.assertRaisesRegex(ValueError, "PORT_MAPPING"):
            ctle.prepare_netlist(source, topology)

    def test_explicit_mapping_file_overrides_default_signal_names(self):
        ports = dict(in_p="a", in_n="b", out_p="c", out_n="d")
        source = self.netlist("vdd!", ports)
        mapping_file = self.root / "port_map.json"
        mapping_file.write_text(
            json.dumps({**ports, "vdd": "vdd!"}), encoding="utf-8")
        topology, _ = self.preflight(
            source, {"CTLE_PORTS_JSON": str(mapping_file)})
        self.assertEqual(topology["ports"], ports)
        self.assertEqual(topology["nodes"]["vdd"], "vdd!")


if __name__ == "__main__":
    unittest.main()
