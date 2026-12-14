import os
import pandas as pd
import networkx as nx
from itertools import combinations
import re

# Define node types and lookup table as provided
node_types = {
    'pmos4': lambda i: [f'PM{i}_D', f'PM{i}_G', f'PM{i}_S', f'PM{i}_B'],
    'nmos4': lambda i: [f'NM{i}_D', f'NM{i}_G', f'NM{i}_S', f'NM{i}_B'],
    'npn': lambda i: [f'NPN{i}_C', f'NPN{i}_B', f'NPN{i}_E'],
    'pnp': lambda i: [f'PNP{i}_C', f'PNP{i}_B', f'PNP{i}_E'],
    'resistor': lambda i: [f'R{i}_P', f'R{i}_N'],
    'capacitor': lambda i: [f'C{i}_P', f'C{i}_N'],
    'inductor': lambda i: [f'L{i}_P', f'L{i}_N'],
    'diode': lambda i: [f'DIO{i}_P', f'DIO{i}_N'],
    'XOR': lambda i: [f'XOR{i}_A', f'XOR{i}_B', f'XOR{i}_VDD', f'XOR{i}_VSS', f'XOR{i}_Y'],
    'PFD': lambda i: [f'PFD{i}_A', f'PFD{i}_B', f'PFD{i}_QA', f'PFD{i}_QB', f'PFD{i}_VDD', f'PFD{i}_VSS'],
    'INVERTER': lambda i: [f'INVERTER{i}_A', f'INVERTER{i}_Q', f'INVERTER{i}_VDD', f'INVERTER{i}_VSS'],
    'TRANSMISSION_GATE': lambda i: [f'TRANSMISSION_GATE{i}_A', f'TRANSMISSION_GATE{i}_B', f'TRANSMISSION_GATE{i}_C', f'TRANSMISSION_GATE{i}_VDD', f'TRANSMISSION_GATE{i}_VSS'],
    'VDD': lambda i: ['VDD'],
    'VSS': lambda i: ['VSS'],
    'VIN': lambda i: [f'VIN{i}'],
    'IIN': lambda i: [f'IIN{i}'],
    'VOUT': lambda i: [f'VOUT{i}'],
    'IOUT': lambda i: [f'IOUT{i}'],
    'VB': lambda i: [f'VB{i}'],
    'IB': lambda i: [f'IB{i}'],
    'VCONT': lambda i: [f'VCONT{i}'],
    'VCLK': lambda i: [f'VCLK{i}'],
    'VCM': lambda i: [f'VCM{i}'],
    'VREF': lambda i: [f'VREF{i}'],
    'IREF': lambda i: [f'IREF{i}'],
    'VRF': lambda i: [f'VRF{i}'],
    'VLO': lambda i: [f'VLO{i}'],
    'VIF': lambda i: [f'VIF{i}'],
    'VBB': lambda i: [f'VBB{i}'],
    'LOGICA': lambda i: [f'LOGICA{i}'],
    'LOGICB': lambda i: [f'LOGICB{i}'],
    'LOGICD': lambda i: [f'LOGICD{i}'],
    'LOGICF': lambda i: [f'LOGICF{i}'],
    'LOGICG': lambda i: [f'LOGICG{i}'],
    'LOGICQ': lambda i: [f'LOGICQ{i}'],
    'LOGICQA': lambda i: [f'LOGICQA{i}'],
    'LOGICQB': lambda i: [f'LOGICQB{i}'],
    'VLATCH': lambda i: [f'VLATCH{i}'],
    'VHOLD': lambda i: [f'VHOLD{i}'],
    'VTRACK': lambda i: [f'VTRACK{i}']
}

lookup = {
    'PM_D': 2,
    'PM_G': 3,
    'PM_S': 4,
    'PM_B': 5,
    'NM_D': 6,
    'NM_G': 7,
    'NM_S': 8,
    'NM_B': 9,
    'NPN_C': 10, 
    'NPN_B': 11, 
    'NPN_E': 12,
    'PNP_C': 13, 
    'PNP_B': 14, 
    'PNP_E': 15,
    'R_P': 16,
    'R_N': 17,
    'C_P': 18,
    'C_N': 19,
    'L_P': 20, 
    'L_N': 21,
    'DIO_P': 22, 
    'DIO_N': 23,
    'XOR_A': 24,
    'XOR_B': 25, 
    'XOR_VDD': 26, 
    'XOR_VSS': 27, 
    'XOR_Y': 28,
    'PFD_A': 29, 
    'PFD_B': 30, 
    'PFD_QA': 31, 
    'PFD_QB': 32, 
    'PFD_VDD': 33, 
    'PFD_VSS': 34,
    'INVERTER_A': 35, 
    'INVERTER_Q': 36, 
    'INVERTER_VDD': 37, 
    'INVERTER_VSS': 38,
    'TRANSMISSION_GATE_A': 39, 
    'TRANSMISSION_GATE_B': 40, 
    'TRANSMISSION_GATE_C': 41, 
    'TRANSMISSION_GATE_VDD': 42, 
    'TRANSMISSION_GATE_VSS': 43,
    'VDD': 44,
    'VSS': 45,
    'VIN': 46,
    'IIN': 47,
    'VOUT': 48,
    'IOUT': 49,
    'VB': 50,
    'IB': 51,
    'VCONT': 52,
    'VCLK': 53,
    'VCM': 54,
    'VREF': 55,
    'IREF': 56,
    'VRF': 57,
    'VLO': 58,
    'VIF': 59,
    'VBB': 60,
    'LOGICA': 61,
    'LOGICB': 62,
    'LOGICD': 63,
    'LOGICF': 64,
    'LOGICG': 65,
    'LOGICQ': 66,
    'LOGICQA': 67,
    'LOGICQB': 68,
    'VLATCH': 69,
    'VHOLD': 70,
    'VTRACK': 71   
}

# Convert GSpan format graph into a networkx graph
def gspan_to_nx(graph_gspan, lookup):
    G = nx.Graph()
    node_mapping = {}

    for line in graph_gspan.split("\n"):
        if line.startswith("v"):
            parts = line.split()
            node_id, label = int(parts[1]), int(parts[2])
            node_label = [k for k, v in lookup.items() if v == label][0]
            G.add_node(node_id, label=node_label)
            node_mapping[node_id] = node_label

        elif line.startswith("e"):
            parts = line.split()
            src, tgt, edge_label = int(parts[1]), int(parts[2]), int(parts[3])
            G.add_edge(src, tgt, label=edge_label)

    return G, node_mapping

# Strip numeric parts from node labels
def strip_node_label(node_label):
    for node_type, pattern_generator in node_types.items():
        for pattern in pattern_generator(r'\d+'):  # Regex to identify the number part
            if re.match(pattern, node_label):
                return re.sub(r'\d+', '', node_label)  # Remove the numeric part
    return node_label  # Return original label if no match

def is_isomorphic_with_constraints(target_graph, candidate_graph, isolated_nodes):
    GM = nx.isomorphism.GraphMatcher(candidate_graph, target_graph,
                                      node_match=lambda n1, n2: n1['label'] == n2['label'])

    independent_mappings = []
    visited_nodes = set()

    for subgraph_mapping in GM.subgraph_isomorphisms_iter():
        # Check if the mapping overlaps with previously found mappings
        if any(graphnode in visited_nodes for graphnode in subgraph_mapping):
            continue

        # Check constraints for isolated nodes
        for graphnode, subgraphnode in subgraph_mapping.items():
            if subgraphnode in isolated_nodes:
                # Ensure the node's degree matches the target graph's degree
                if candidate_graph.degree[graphnode] != target_graph.degree[subgraphnode]:
                    break  # Constraint violated; check next mapping
        else:
            # All constraints satisfied for this mapping
            independent_mappings.append(subgraph_mapping)
            visited_nodes.update(subgraph_mapping.keys())

    # Return whether mappings exist, the count of mappings, and the mappings themselves
    return len(independent_mappings) > 0, len(independent_mappings), independent_mappings

target_graph_data = """
t # 58
v 0 44
v 3 50
v 6 2
v 7 3
v 8 4
v 9 5
e 0 8 2
e 0 9 2
e 3 7 2
e 6 7 2
e 6 9 2
e 7 8 2
e 8 9 2
"""

isolated_vertices = {7, 8, 9}
non_isolated_lookup = {
0: 'SG5_VDD',
3: 'SG5_VB',
6: 'SG5_termA'
}

# Convert target graph to networkx
target_graph, target_node_mapping = gspan_to_nx(target_graph_data, lookup)

# Directories to process
base_dirs = []
# Define ranges for each directory
ranges = {
}

# Load ignore list
ignore_dirs = set()
with open("isomorphic_graphs.txt", "r") as f:
    for line in f:
        path_parts = line.strip().split('/')
        if len(path_parts) >= 2:
            ignore_dirs.add(f"{path_parts[0]}/{path_parts[1]}")

# Process each directory
results = []
id = 0
for base_dir in base_dirs:
    end = ranges[base_dir]

    for i in range(1, end):
        number = str(i)
        dir_path = f"{base_dir}/{number}"
        print(f"Processing directory: {dir_path}")
        
        if dir_path in ignore_dirs:
            continue

        input_file = os.path.join(base_dir, number, f'Graph{number}_compress5.csv')
        if os.path.exists(input_file):
            # Load candidate graph
            df = pd.read_csv(input_file, index_col=0)

            # Create both simplified and original graphs
            G_simplified = nx.Graph()
            G_original = nx.Graph()
            for idx, node_label in enumerate(df.index):
                # Add nodes to both graphs
                simplified_label = strip_node_label(node_label)
                G_simplified.add_node(idx, label=simplified_label)
                G_original.add_node(idx, label=node_label)  # Keep exact label in the original graph
                
                # Add edges to both graphs
                for jdx, value in enumerate(df.iloc[idx]):
                    if value != 0:
                        G_simplified.add_edge(idx, jdx, label=value)
                        G_original.add_edge(idx, jdx, label=value)

            # Check for isomorphism using the simplified graph
            check_result, mapping_num, mappings = is_isomorphic_with_constraints(target_graph, G_simplified, isolated_vertices)
            if check_result:
                for mapping in mappings:
                    # Use the original graph to report exact labels
                    mapped_nodes = {G_original.nodes[candidate_graph_node]['label']: target_node_mapping[target_graph_node]
                                    for candidate_graph_node, target_graph_node in mapping.items()}
                    results.append(f"{dir_path} mapping num: {mapping_num} nodes: {mapped_nodes}")
                    
                    # Process the original graph for isolated and non-isolated vertices
                    G_cleaned = G_original.copy()

                    # Remove isolated vertices based on the mapping
                    original_isolated_nodes = [node for node, mapped_node in mapping.items() if mapped_node in isolated_vertices]
                    # print(original_isolated_nodes)
                    G_cleaned.remove_nodes_from(original_isolated_nodes)
                    # print(G_cleaned.nodes(data=True))

                    # Replace labels of non-isolated vertices based on the lookup table
                    original_non_isolated_nodes = {
                        node: non_isolated_lookup[mapped_node] for node, mapped_node in mapping.items() if mapped_node in non_isolated_lookup
                    }
                    # print(original_non_isolated_nodes)
                    for original_node, new_label in original_non_isolated_nodes.items():
                        G_cleaned.nodes[original_node]['label'] = new_label  # Update label in the graph

                    target_order = [0, 3, 6]  # Desired order of mapped nodes
                    nodes_cycle = []

                    # Map target_order to actual nodes in G_cleaned using mapping
                    for target in target_order:
                        for node, mapped_node in mapping.items():
                            if mapped_node == target:
                                nodes_cycle.append(node)
                                break  # Move to the next target after finding the match

                    # Debugging: Print the ordered nodes_cycle
                    print(f"Ordered nodes_cycle: {nodes_cycle}")

                    # Connect the nodes in the specified order to form a cycle
                    for k in range(len(nodes_cycle)):
                        G_cleaned.add_edge(nodes_cycle[k], nodes_cycle[(k + 1) % len(nodes_cycle)])

                    # Remove any edges within the cycle that do not follow the specified order
                    valid_edges = {(nodes_cycle[k], nodes_cycle[(k + 1) % len(nodes_cycle)]) for k in range(len(nodes_cycle))}
                    valid_edges |= {(b, a) for a, b in valid_edges}  # Include both directions for undirected edges

                    # Check and remove invalid edges
                    for u, v in list(G_cleaned.edges()):
                        if u in nodes_cycle and v in nodes_cycle and (u, v) not in valid_edges:
                            print(f"Removing invalid edge: {u} -> {v}")
                            G_cleaned.remove_edge(u, v)


                    # Renumber PM nodes sequentially
                    pm_nodes = {}
                    pm_counter = 1

                    # Group all PM nodes by their "base number"
                    for node, data in G_cleaned.nodes(data=True):
                        label = data['label']
                        match = re.match(r'(PM)(\d+)(_D|_G|_S|_B)', label)
                        if match:
                            base, pm_number, suffix = match.groups()
                            pm_number = int(pm_number)  # Convert pm_number to an integer
                            if pm_number not in pm_nodes:
                                pm_nodes[pm_number] = []
                            pm_nodes[pm_number].append((node, suffix))

                    # Sort and remap the PM nodes to sequential numbers
                    sorted_pm_numbers = sorted(pm_nodes.keys())
                    # print(sorted_pm_numbers)
                    pm_mapping = {}  # Mapping from old to new labels

                    for old_number in sorted_pm_numbers:
                        new_number = pm_counter
                        for node, suffix in pm_nodes[old_number]:
                            old_label = G_cleaned.nodes[node]['label']
                            new_label = f"PM{new_number}{suffix}"
                            pm_mapping[node] = new_label
                        pm_counter += 1
                    # print(pm_mapping)
                    # Apply the new labels to the graph
                    for node, new_label in pm_mapping.items():
                        G_cleaned.nodes[node]['label'] = new_label

                    # Convert the modified graph back to a DataFrame (2D adjacency matrix)
                    df_compressed = nx.to_pandas_adjacency(G_cleaned, dtype=int)

                    # Update the index and columns to use node labels
                    label_list = []
                    # print(G_cleaned.nodes(data=True))
                    for node, data in G_cleaned.nodes(data=True):
                        # print(data)
                        # print(data['label'])
                        label_list.append(data['label'])
                    df_compressed.index = df_compressed.columns = label_list

                    # Save the updated DataFrame to a CSV file
                    output_file = os.path.join(base_dir, number, f'Graph{number}_compress6.csv')
                    df_compressed.to_csv(output_file)
            else:
                output_file = os.path.join(base_dir, number, f'Graph{number}_compress6.csv')
                df.to_csv(output_file) 

# Save results
with open("isomorphic_results6.txt", "w") as f:
    for result in results:
        f.write(f"{result}\n")

print(f"Identified {len(results)} directories with isomorphic graphs. Results saved to isomorphic_results.txt.")
