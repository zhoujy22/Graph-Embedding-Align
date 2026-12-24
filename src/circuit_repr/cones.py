"""Register/output fan-in cones, cut at state boundaries; content-addressed encoding."""
import hashlib
import json
from collections import defaultdict, OrderedDict
from pathlib import Path
import torch

CONE_FORMAT = 'register_output_fanin_v1'
REGISTERS = {'$dff','$dffe','$adff','$adffe','$aldff','$aldffe','$sdff','$sdffe','$sdffce','$dffsr','$dffsre','$dlatch','$adlatch','$dlatchsr'}


def extract_cones(netlist, vocabulary):
    modules = netlist['modules']
    if len(modules) != 1: raise ValueError('Expected flattened single-module netlist')
    mod = next(iter(modules.values()))
    if mod.get('memories'): raise ValueError('Unlowered memory')
    nodes={}; drivers=defaultdict(list); sinks=defaultdict(list)
    def connect(node, port, bits, direction):
        if direction not in ('input','output'): raise ValueError('Unsupported port direction')
        for offset,bit in enumerate(bits):
            if isinstance(bit,int): (drivers if direction=='output' else sinks)[bit].append((node,port,offset))
    for name,c in sorted(mod['cells'].items()):
        if c['type'] not in vocabulary: raise ValueError('Unknown cell type '+c['type'])
        node='cell::'+name
        nodes[node]=dict(type=c['type'],register=c['type'] in REGISTERS,parameters=c.get('parameters',{}),connections=c['connections'],directions=c['port_directions'])
        for port,bits in c['connections'].items():connect(node,port,bits,c['port_directions'][port])
    for name,p in sorted(mod['ports'].items()):
        direction=p['direction']
        if direction not in ('input','output'):raise ValueError('Inout is unsupported')
        node='port::'+direction+'::'+name
        nodes[node]=dict(type='[PORT_'+direction.upper()+']',register=False,parameters={},connections={name:p['bits']},directions={name:'output' if direction=='input' else 'input'})
        connect(node,name,p['bits'],'output' if direction=='input' else 'input')
    incoming=defaultdict(list)
    for bit,targets in sinks.items():
        if len(drivers[bit])!=1:raise ValueError('Undriven/multiply driven net')
        src,sp,so=drivers[bit][0]
        for dst,dp,do in targets:
            if nodes[dst]['register'] and dp in ('CLK','C'):continue
            incoming[dst].append((src,sp,so,dst,dp,do))
    endpoints=sorted(n for n,v in nodes.items() if v['register'] or n.startswith('port::output::'))
    if not endpoints:raise ValueError('No register or output endpoints')
    cone_ids={n:'C'+str(i) for i,n in enumerate(endpoints)}
    input_ids={n:'I'+str(i) for i,n in enumerate(sorted(n for n in nodes if n.startswith('port::input::')))}
    cones=[]
    for endpoint in endpoints:
        visited={endpoint}; edges=[]; boundary=set();pending=[endpoint];expanded=set()
        while pending:
            node=pending.pop()
            if node in expanded:continue
            expanded.add(node)
            for edge in incoming[node]:
                src=edge[0];edges.append(edge);visited.add(src)
                if nodes[src]['register'] or src in input_ids:
                    boundary.add(src)
                else:pending.append(src)
        # A feedback endpoint needs a separate boundary copy of its previous Q.
        ids=sorted(visited); local={n:i for i,n in enumerate(ids)}
        feedback=endpoint in boundary
        x=[];attributes=[]
        for node_position,n in enumerate(ids+([endpoint] if feedback else [])):
            v=nodes[n];feature=[0.]*(len(vocabulary)+1);feature[vocabulary[v['type']]]=1.;feature[-1]=float(v['register']);x.append(feature)
            # Include widths, signedness, constants and pin roles in textual context.
            boundary_copy = v['register'] and (n != endpoint or node_position == len(ids))
            ports = {p:bits for p,bits in v['connections'].items() if not boundary_copy or v['directions'][p]=='output'}
            attributes.append(dict(type=v['type'],parameters={} if boundary_copy else v['parameters'],ports={p:dict(width=len(bits),direction=v['directions'][p],constants=[[i,b] for i,b in enumerate(bits) if isinstance(b,str)]) for p,bits in sorted(ports.items())}))
        detailed=[]
        for src,sp,so,dst,dp,do in sorted(set(edges)):
            si=len(ids) if feedback and src==endpoint else local[src]
            detailed.append([si,sp,so,local[dst],dp,do])
        pairs=sorted({(e[0],e[3]) for e in detailed})
        edge_index=[[a for a,b in pairs],[b for a,b in pairs]]
        content=dict(format=CONE_FORMAT,endpoint_index=local[endpoint],x=x,edge_index=edge_index,attributes=attributes,pin_edges=detailed)
        key=hashlib.sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        cones.append(dict(id=cone_ids[endpoint],endpoint=endpoint,key=key,endpoint_index=local[endpoint],
                          boundary_nodes={str(len(ids) if feedback and n==endpoint else local[n]):cone_ids.get(n,input_ids.get(n)) for n in sorted(boundary)},x=x,edge_index=edge_index,
                          sources=sorted(cone_ids.get(n,input_ids.get(n)) for n in boundary),
                          attributes=attributes,pin_edges=detailed))
    return dict(format=CONE_FORMAT,inputs=list(input_ids.values()),cones=cones)


class FrozenConeCache:
    """Per-model bounded CPU LRU. Never cache trainable projector outputs."""
    def __init__(self,capacity=8192):self.capacity=capacity;self.values=OrderedDict();self.hits=0;self.misses=0
    def clear(self):self.values.clear()
    def encode(self,cone,encoder,device):
        if any(p.requires_grad for p in encoder.parameters()):raise ValueError('Caching requires frozen encoder')
        key=cone['key']
        if key in self.values:
            self.hits+=1;value=self.values.pop(key);self.values[key]=value
        else:
            self.misses+=1;encoder.eval()
            # Stable cache precision irrespective of the caller's BF16 context.
            with torch.no_grad(),torch.autocast(device_type=torch.device(device).type,enabled=False):
                value=encoder(torch.tensor(cone['x'],dtype=torch.float32,device=device),torch.tensor(cone['edge_index'],dtype=torch.long,device=device)).detach().float().cpu()
            self.values[key]=value
            if len(self.values)>self.capacity:self.values.popitem(last=False)
        return value.to(device)


def load_cones(member):
    if 'cone_path' not in member:raise ValueError('Missing cone_path: re-import with netlist artifacts')
    data=json.loads(Path(member['cone_path']).read_text())
    if data.get('format')!=CONE_FORMAT or not data['cones']:raise ValueError('Unsupported/empty cone representation')
    return data


def register_endpoints(member, data):
    """v1 stored only positional IDs. Recover the original ordering from its own netlist."""
    cones = data['cones']
    if all('endpoint' in c for c in cones):
        names = [c['endpoint'] for c in cones]
    else:
        path = Path(member['graph_path']).with_name('design_yosys_netlist.json')
        if not path.is_file():
            raise ValueError(f'Missing {path} for legacy cone matching. Restore netlists or use --consistency-mode global')
        module, = json.loads(path.read_text())['modules'].values()
        names = sorted(['cell::' + n for n, c in module['cells'].items() if c['type'] in REGISTERS]
                       + ['port::output::' + n for n, p in module['ports'].items() if p['direction'] == 'output'])
        if any(c['id'] != f'C{i}' for i, c in enumerate(cones)):
            raise ValueError('Legacy cone order mismatch. Reimport this dataset.')
    if len(names) != len(cones) or len(set(names)) != len(names):
        raise ValueError('Inconsistent cone endpoints')
    result = {}
    for i, (name, cone) in enumerate(zip(names, cones)):
        kind = cone['attributes'][cone['endpoint_index']]['type']
        if name.startswith('cell::') != (kind in REGISTERS):
            raise ValueError('Cone endpoint type mismatch')
        if kind in REGISTERS:
            result[name] = i
    return result


def topology_prompt(data, connectivity_only=False):
    # No source names, measured PPA or reference descriptions.
    connectivity=[dict(id=c['id'],sources=c['sources']) for c in data['cones']]
    if connectivity_only:
        return ('Cone tokens above are C0, C1, ... in order. Each line lists the sources of a '
                'register or output cone. Cj denotes previous register state, Ii a primary input.\n'
                + '\n'.join(c['id'] + '<-' + ','.join(c['sources']) for c in data['cones']))
    details=[dict(id=c['id'],endpoint_node=c['endpoint_index'],boundary_nodes=c['boundary_nodes'],nodes=c['attributes'],pin_edges=c['pin_edges']) for c in data['cones']]
    return ('Cone tokens below are ordered C0, C1, ... . Each encodes a register/output fan-in cone, '
            'cut at upstream registers and primary inputs. Sources Cj denote previous register state; '
            'Ii denote primary inputs. Cones may overlap in combinational logic.\n'
            +json.dumps(dict(inputs=data['inputs'],connectivity=connectivity,local_structure=details),separators=(',',':')))
