"""Adapted from falcon_code/data_modules/netlist2graph.py for formal CTLE templates."""

import re

import networkx as nx
import yaml

from data_modules.graph_convertor import networkx_to_pyg
from prepare_dataset import CLASSES, dump, old, require, write_yaml

GND_LIST = ["0", "GND", "gnd"]


def preprocess_netlist(netlist_content):
    """
    Preprocess the netlist to combine multi-line entries into single lines.

    Args:
        netlist_content (list of str): List of netlist lines.

    Returns:
        list of str: Preprocessed netlist with multi-line entries combined.
    """
    combined_lines = []
    buffer = ""

    for line in netlist_content:
        if (
            line.startswith("//") or line.strip() == ""
        ):  # 如果是注释行或者空行，就不执行下面的代码，直接处理下一行
            continue

        # Strip leading and trailing whitespace
        line = line.strip()  # 删除字符串首尾的空白字符

        # Check if the line ends with a backslash (\), indicating continuation
        if line.endswith("\\"):
            # Add the current line to the buffer, removing the backslash
            buffer += (
                line[:-1] + ""
            )  # Remove '\' and add a space ，   从字符串开头取到倒数第二个字符，删除最后一个字符
        else:
            # Add the final part of the line to the buffer
            buffer += line
            # Store the combined line and reset the buffer
            combined_lines.append(buffer.strip())
            buffer = ""

    return combined_lines


def parse_netlist_line(line):
    """
    Parses a single netlist line into its components.

    Args:
        line (str): A single line from the netlist.

    Returns:
        tuple: A tuple containing:
            - comp_name (str): The name of the component.
            - nodes (list of str): The list of nodes connected by the component.
            - comp_type (str): The type of the component (e.g., 'nmos', 'capacitor').
            - attributes (dict): A dictionary of the component's attributes.
        If the line doesn't match the expected format, returns (None, None, None, None).
    """
    # Use a regular expression to extract the component name, nodes, type, and attributes
    match = re.match(r"(\S+)\s+\((.*?)\)\s+(\S+)(.*)", line)

    if match:
        # Group 1: Component name (e.g., "N2", "C1", "R1")
        comp_name = match.group(1)

        # Group 2: Nodes (e.g., "net1 net2 GND") - split into a list
        nodes = match.group(2).split()

        # Group 3: Component type (e.g., "nmos", "capacitor")
        comp_type = match.group(3)

        # Group 4: Attributes (e.g., "w=W l=45.0n ...") - extract into a dictionary
        attributes = extract_attributes(match.group(4).strip())

        # Return the parsed components
        return comp_name, nodes, comp_type, attributes

    # If the line doesn't match the expected format, return None for all parts
    return None, None, None, None


def extract_attributes(attribute_string):
    """
    Extracts key-value pairs or standalone attributes from a netlist string.

    Args:
        attribute_string (str): The string containing attributes.

    Returns:
        dict: A dictionary of attributes with keys and their corresponding values.
    """
    # Regular expression to match key-value pairs
    pattern = r"(\w+)=([^=]+?)(?=\s\w+=|$)"  # Matches key=value pairs

    # Find all matches using regex
    matches = re.findall(pattern, attribute_string)

    # Convert matches to a dictionary
    attributes = {key: value.strip() for key, value in matches}

    return attributes


def netlist_to_graph(netlist_content, values):
    """
    Converts a netlist to a graph representation using NetworkX.

    Args:
        netlist_content (list of str): List of strings representing the lines of a netlist.
        values (dict): A dictionary containing replacement values for attributes.

    Returns:
        networkx.MultiGraph: A MultiGraph representation of the netlist,
                             where nodes represent circuit nodes and edges represent components.
    """
    # Initialize a MultiGraph to allow multiple edges between nodes
    G = nx.MultiGraph()  # 如注释，创建一个空图

    # Preprocess the netlist to handle multi-line entries
    netlist_content = preprocess_netlist(netlist_content)  # 将 Netlist 中跨越多行的器件描述合并成一

    # Iterate over each line in the netlist
    for line in netlist_content:
        # Skip comments and blank lines
        if line.startswith("//") or line.strip() == "":
            continue

        # 可以看到这里他是以component为主体
        # Parse the line into component name, nodes, type, and attributes   把一整行 Netlist 拆解成器件名称、连接节点、器件类型和器件属性四部分
        comp_name, nodes, comp_type, attributes = parse_netlist_line(line)

        # Replace and evaluate attribute values based on the provided dictionary
        require(comp_name and nodes, f"bad netlist line {line}")
        numeric_dict, parametric_dict = {}, {}
        for key, value in attributes.items():
            if key == "type":
                numeric_dict[key] = value
            elif value in values:
                numeric_dict[key] = float(values[value])
            elif value.isidentifier():
                parametric_dict[key] = value
            else:
                numeric_dict[key] = float(value)
        computation_dict = {}

        for idx in range(len(nodes)):
            nodes[idx] = nodes[idx].replace("\\", "")

        # If the component name is valid, process the edges in the graph
        if comp_name:
            # Iterate over all pairs of nodes connected by the component
            for i in range(len(nodes) - 1):
                for j in range(i + 1, len(nodes)):
                    # Skip edges where both nodes are in the ground list
                    if nodes[i] in GND_LIST and nodes[j] in GND_LIST:
                        continue

                    if comp_type == "nmos" or comp_type == "pmos":
                        # Skip invalid connections for nmos and pmos components
                        # 因为该Netlist的MOS端口顺序是：(D G S B)索引3对应Bulk;
                        # falcon不表示bulk边?
                        if j == 3:
                            continue
                        # Append specific labels to comp_type based on the indices (i, j)
                        if i == 0 and j == 1:
                            labeled_comp_type = f"{comp_type}_DG"
                        elif i == 0 and j == 2:
                            labeled_comp_type = f"{comp_type}_DS"
                        elif i == 1 and j == 2:
                            labeled_comp_type = f"{comp_type}_GS"
                    elif comp_type == "balun":
                        # Skip invalid connections for balun components
                        if i != 0:
                            break
                        # Append specific labels to comp_type
                        elif j == 1:
                            labeled_comp_type = f"{comp_type}_D1"
                        elif j == 2:
                            labeled_comp_type = f"{comp_type}_D2"
                    else:
                        labeled_comp_type = comp_type  # No change for other cases

                    # Normalize ground node names to 'GND'
                    if nodes[j] in GND_LIST:
                        nodes[j] = "GND"
                    if nodes[i] in GND_LIST:
                        nodes[i] = "GND"

                    # Add an edge to the graph with all relevant attributes
                    G.add_edge(
                        nodes[j],
                        nodes[i],
                        component=labeled_comp_type,  # Type of the component (e.g., nmos, resistor)
                        name=comp_name,  # Name of the component
                        numeric_attrs=numeric_dict,  # Numeric attributes of the component
                        parametric_attrs=parametric_dict,  # Parametric attributes of the component
                        computing_attrs=computation_dict,  # Computed attributes of the component
                    )

    # Return the constructed graph
    return G


# Main function to process all netlists


def canonical_netlist(folder):
    """Only instance lines. Preserve the complete model expressions in template.scs."""
    spec = old.jread(folder / "design.json")
    template = folder / "template.scs"
    if not template.exists():
        raise FileNotFoundError(f"BLOCKED: supply {template} with symbol bindings in design.json")
    if spec["template_sha256"]:
        require(old.sha(template) == spec["template_sha256"], f"{template} changed")
    pins = {d["name"]: [d[k] for k in "dgsb"] for d in spec["devices"]}
    fields = {p["netlist"]: p["field"] for p in spec["parameters"]}
    binding = {field: [] for field in spec["order"]}
    instances = {}
    lines = []
    for line in preprocess_netlist(template.read_text(encoding="utf8").splitlines()):
        name, nodes, kind, attrs = parse_netlist_line(line)
        if not name:
            require(
                line.split()[0]
                in {
                    "simulatorOptions",
                    "ac",
                    "modelParameter",
                    "element",
                    "outputParameter",
                    "designParamVals",
                    "primitives",
                    "subckts",
                    "save",
                    "saveOptions",
                },
                f"unsupported statement {line[:80]}",
            )
            continue
        name = name.replace("\\", "")
        nodes = [n.replace("\\", "") for n in nodes]
        require(name not in instances, name)
        instances[name] = dict(model=kind, terminals=nodes)
        if kind == spec["mos"]["mos_cell"] == "nmos_rf_ulvt_nw":
            require(nodes == pins.pop(name) and nodes[2] == nodes[3], f"{name} DGSB mismatch")
            require(
                float(attrs["nr"]) == spec["mos"]["number_of_fingers"]
                and float(attrs["multi"]) == spec["mos"]["multiplicity"],
                name,
            )
            kind = "nmos"
            attrs = dict(w=attrs["wr"], l=attrs["lr"], nf=attrs["nr"], m=attrs["multi"])
        else:
            require(
                len(nodes) == 2
                and kind in {"resistor", "capacitor", "inductor", "vsource", "isource"},
                f"unsupported device {name} {kind}",
            )
            if kind == "vsource":
                if nodes[0] in [spec["ports"]["in_p"], spec["ports"]["in_n"]]:
                    side = "plus" if nodes[0] == spec["ports"]["in_p"] else "minus"
                    angle = spec["conditions"][f"phase_{side}_deg"]
                    require(attrs["mag"] == "Vdc" and float(attrs.get("phase", 0)) == angle, name)
                    attrs["phase"] = str(angle)
                else:
                    require(attrs["dc"] == "Vdd", name)
                    attrs.setdefault("mag", "0")
                    attrs.setdefault("phase", "0")
        for key, symbol in attrs.items():
            if symbol in fields:
                field = fields[symbol]
                binding[field].append(f"{name}.{key}")
                attrs[key] = field
        lines.append(
            f"{name} ({' '.join(nodes)}) {kind} " + " ".join(f"{k}={v}" for k, v in attrs.items())
        )
    require(not pins and all(binding.values()), f"incomplete mapping {folder.name} {binding}")
    return lines, dict(instances=instances, bindings=binding, ports=spec["ports"])


def process_all_netlists(root, out):
    graphs, templates, sources = {}, {}, {"none"}
    for t in CLASSES:
        folder = root / t
        lines, mapping = canonical_netlist(folder)
        values = yaml.safe_load((folder / "values.yaml").read_text(encoding="utf8"))
        require(values == old.jread(folder / "design.json")["fixed"], f"{t} fixed values")
        graph = netlist_to_graph(lines, values)
        require(set(mapping["ports"].values()) <= set(graph.nodes) and nx.is_connected(graph), t)
        data, nodes, attrs = networkx_to_pyg(graph)
        require({a["name"] for a in attrs.values()} == set(mapping["instances"]), t)
        for a in attrs.values():
            kind = a["component"].split("_")[0]
            sources.add(a["numeric_attrs"].get("type", "none"))
            keys = sorted((set(a["numeric_attrs"]) | set(a["parametric_attrs"])) - {"type"})
            require(keys and templates.setdefault(kind, keys) == keys, f"{kind} slot mismatch")
            require(set(a["parametric_attrs"].values()) <= mapping["bindings"].keys(), a)
        graphs[t] = dict(
            x=data.x.tolist(),
            edge_index=data.edge_index.tolist(),
            node_mapping=nodes,
            edge_attr_dict={str(k): v for k, v in attrs.items()},
            **mapping,
        )
        dest = out / t
        dest.mkdir(exist_ok=True)
        (dest / "netlist").write_text("\n".join(lines) + "\n", encoding="utf8")
        dump(dest / "graph.json", graphs[t])
    vocab = dict(
        region={"none": 0},
        fundname={"none": 0},
        source_type={v: i for i, v in enumerate(sorted(sources))},
    )
    write_yaml(out / "param_templates.yaml", templates)
    write_yaml(out / "str_params_templates.yaml", vocab)
    return graphs, templates
