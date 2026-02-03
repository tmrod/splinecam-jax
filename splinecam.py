import numpy as np

import jax.numpy as jnp
import jax.random as jr
import jax
import equinox as eqx

import graph_tool as gt
from graph_tool.draw import graph_draw
from graph_tool import topology
from graph_tool.generation import complete_graph
from graph_tool.spectral import incidence

from collections.abc import Callable

import matplotlib.pyplot as plt



def relucam(x):
    _splinecam_preacts.append(x.flatten())
    return jax.nn.relu(x)

def abscam(x):
    _splinecam_preacts.append(x.flatten())
    return jnp.abs(x)

def relu6cam(x):
    _splinecam_preacts.append(jnp.stack((x,x-6)).flatten())
    return jax.nn.relu6(x)

def hardsigmoidcam(x):
    _splinecam_preacts.append(jnp.stack((x+3,x-3)).flatten())
    return jax.nn.hard_sigmoid(x)
    
def hardtanhcam(x):
    _splinecam_preacts.append(jnp.stack((x+1,x-1)).flatten())
    return jax.nn.hard_tanh(x)
    
    
    
class SplineCamModelWrapper(eqx.Module):
    model: eqx.Module

    def __init__(self, model,
                 activation_replacements=[
                     (jax.nn.relu, relucam),
                     (jnp.abs, abscam),
                     (jax.nn.relu6, relu6cam),
                     (jax.nn.hard_sigmoid, hardsigmoidcam),
                     (jax.nn.hard_tanh, hardtanhcam)
                 ]):

        self.model = model

        # replace pytree nodes according to activation_replacements
        for act, actcam in activation_replacements:
            self.model = eqx.filter(self.model, lambda x: x==act,
                                    replace=actcam, inverse=True)

    def __call__(self, x, T=lambda x: x):
        global _splinecam_preacts
        _splinecam_preacts = [] # dummy storage
        y = self.model(T(x))
        return y

    def preacts(self, x, T=lambda x: x):
        global _splinecam_preacts
        _splinecam_preacts = []
        self.model(T(x))
        return _splinecam_preacts

    
    
class SplineCamVisualizer:
    
    def __init__(self):
        self.children = []
        self.G = None
        self.vert_coords = None

    def set_bounding_polytope(self, corners):
        self.vert_coords = corners
        vs = list(range(corners.shape[0]))
        self.graph_from_polytope_cuts(vs)

    def reset(self):
        self.children = []
        
    def draw(self, ax, zs=[], z=-1, maxz=np.inf,
             efilt=lambda G : G.ep['bnd'].fa < 0,
             **kwargs):

        if z>maxz:
            return

        if z in zs or zs==[]:

            gdrawargs = {'vertex_size': 0,
                         'edge_pen_width': 0.01,
                         'edge_start_marker': 'none',
                         'edge_mid_marker': 'none',
                         'edge_end_marker': 'none',
                         'edge_control_points': []}

            gdrawargs.update(kwargs)

            H = gt.GraphView(self.G, efilt=efilt(self.G))
            graph_draw(H, pos=H.vp['pos'],
                       mplfig=ax,
                       **gdrawargs)
            
        for child in self.children:
            
            child.draw(ax, zs=zs, z=z+1, maxz=maxz,
                       efilt=efilt,
                       **kwargs)
            
    def graph_from_polytope_cuts(self, vs, A=None, b=None):

        
        # setup graph
        G = gt.Graph(directed=True)
    
        ebnd = G.new_edge_property('int')
        G.ep['bnd'] = ebnd
        eid = G.new_edge_property('int')
        G.ep['id'] = eid
        vpos = G.new_vertex_property('vector<double>')
        G.vp['pos'] = vpos


        # gather coordinates of corners from self.vert_coords
        vs_loop = vs + [vs[0]]
        dom = self.vert_coords[vs_loop]

        # initial polytope:
        # A_bnd @ x <= b_bnd
        # T_bnd gives tangent direction to each face
        A_bnd = dom[1:] - dom[:-1]
        A_bnd /= np.linalg.norm(A_bnd, axis=-1, keepdims=True)
        A_bnd = A_bnd @ np.array([[0, -1], [1, 0]])
        b_bnd = np.diagonal(A_bnd @ dom[:-1].T).copy()
        c = np.mean(dom[:-1], axis=0) # point in interior
        s = -np.sign(A_bnd @ c - b_bnd)
        A_bnd *= s[...,np.newaxis]
        b_bnd *= s

        # gather both boundary hyperplanes
        # and cutting hyperplanes
        # only worry about those that intersect polytope
        if A is not None and b is not None:

            # count sign patterns at each corner
            mask = np.abs(np.sum(np.sign(dom @ A.T + b), axis=0))
            num_pts = dom.shape[0]

            # only keep hyperplanes that cut polytope
            A = A[mask < num_pts]
            b = b[mask < num_pts]

            # gather boundary ids (set to -1)
            # and edge ids
            bnd_ids = -np.ones(A_bnd.shape[0])
            edge_ids = np.where(mask < num_pts)[0]
            
            A_all = np.vstack([A_bnd, A])
            b_all = np.hstack((b_bnd, -b))
            edge_ids = np.hstack((bnd_ids, edge_ids))
        else:
            A_all = A_bnd
            b_all = b_bnd
            edge_ids = -np.ones(A_all.shape[0])

        T_all = A_all @ np.array([[0, 1], [-1, 0]])



        # construct set of vertex coordinates
        # and hyperplane-to-vertex map
        hyp_to_vert_dict = {}
        next_vert = 0
        vert_coords = np.zeros((A_all.shape[0]**2,2))
        for h_idx, (normal, offset) in enumerate(zip(A_all, b_all)):
            hyp_to_vert_dict[h_idx] = []
    
            # if this is the first of the new planes, skip this step
            if h_idx == 0:
                continue

            A1 = A_all[:h_idx]
            b1 = b_all[:h_idx]

            # solve a bunch of linear systems
            normal_A1 = np.stack((np.outer(np.ones(h_idx), normal), A1)).transpose(1, 0, 2)
            normal_A1_pinv = np.linalg.pinv(normal_A1)

            offset_b1 = np.stack((offset*np.ones(h_idx), b1)).T

            # intersection points between hyperplanes
            # only keep points that are
            # 1. inside polytope
            # 2. actually solve the system (e.g., no parallel planes)
            candidate_vs = np.einsum('ijk,ik->ij', normal_A1_pinv, offset_b1)
            b_err = np.linalg.norm(np.einsum('ijk,ik->ij', normal_A1, candidate_vs) - offset_b1, axis=-1)
            new_vs_idxs = np.where((candidate_vs @ A_bnd.T <= b_bnd + 1e-6).all(axis=-1) * (b_err < 1e-6))[0]

            for idx in new_vs_idxs:
                vert_coords[next_vert] = candidate_vs[idx]
                hyp_to_vert_dict[idx.item()].append(next_vert)
                hyp_to_vert_dict[h_idx].append(next_vert)
                next_vert += 1

            self.vert_coords = np.array(vert_coords[:next_vert])

        # fill in graph attributes
        for i, coord in enumerate(vert_coords):
            vpos[i] = coord

        # populate graph
        num_faces = A_bnd.shape[0]
        for hyp, verts in hyp_to_vert_dict.items():
            if len(verts) == 0:
                continue
        
            tangent = T_all[hyp]

            verts_arr = np.array(list(verts))
            verts_sort = np.argsort(self.vert_coords[verts_arr] @ tangent)
            verts_arr = verts_arr[verts_sort]
            edges_arr = np.vstack([verts_arr[:-1], verts_arr[1:]])

            if hyp < num_faces:
                # np.ones indicates that these are boundary edges
                edges_arr = np.vstack([edges_arr,
                                       np.ones([1,edges_arr.shape[1]]),
                                       edge_ids[hyp]*np.ones([1,edges_arr.shape[1]])])
            else:
                edges_arr = np.vstack([edges_arr,
                                       -np.ones([1, edges_arr.shape[1]]),
                                       edge_ids[hyp]*np.ones([1,edges_arr.shape[1]])])
        
            G.add_edge_list(edges_arr.T, eprops=[ebnd,eid])
            G.add_edge_list(edges_arr[[1, 0, 2, 3]].T, eprops=[ebnd,eid])

        # store in self
        self.G = G



    def graph_from_decision_boundary(self, scnn, vs, T=lambda x: x):
        
        corners = self.vert_coords[np.array(vs)]

        centroid = jnp.array(np.mean(corners, axis=0))
        A = jax.jacobian(scnn)(centroid, T)
        y = scnn(centroid, T)
        b = y - A @ centroid

        A = np.array(A)
        b = np.array(b)
        
        if b.ndim == 0:
            A = A[np.newaxis,...]
            b = b[np.newaxis,...]
            # calculate decision boundaries
            self.graph_from_polytope_cuts(vs, A=A, b=b)
            
        elif b.shape[0] == 1:
            # calculate decision boundaries
            self.graph_from_polytope_cuts(vs, A=A, b=b)
            
        elif b.shape[0] > 1:
            corner_logits = jax.vmap(scnn,
                                     in_axes=(0, None))(jnp.array(corners), T)
            sign_logits = jnp.argmax(corner_logits, axis=-1)
            unique_signs = np.unique(np.array(sign_logits))

            # do nothing, basically
            if unique_signs.shape[0] == 1:
                self.graph_from_polytope_cuts(vs, A=None, b=None)
                return

            GC = complete_graph(unique_signs.shape[0])
            GC.set_directed(True)
            B1 = np.array(incidence(GC).todense())

            A = B1.T @ A[unique_signs]
            b = B1.T @ b[unique_signs]

            # calculate decision boundaries
            self.graph_from_polytope_cuts(vs, A=A, b=b)
    
    def populate(self, scnn, T=lambda x: x,
                 depth=0, maxdepth=0,
                 db=False):
    
        # final linear output, but calculate decision boundaries
        if (depth == maxdepth) and db:
        
            cycles = find_cycles_in_graph(self.G)

            for cycle in cycles:
            
                child = SplineCamVisualizer()
                child.vert_coords = self.vert_coords.copy()

                # calculate decision boundaries
                child.graph_from_decision_boundary(scnn, cycle, T)
            
                self.children.append(child)

            return
            
        if depth >= maxdepth:
            return

        # identify cycles, create children
        cycles = find_cycles_in_graph(self.G)

        for cycle in cycles:
            child = SplineCamVisualizer()
            child.vert_coords = self.vert_coords.copy()

            corners = child.vert_coords[np.array(cycle)]
            centroid = jnp.array(np.mean(corners, axis=0))
            A = jax.jacobian(scnn.preacts)(centroid, T)[depth]
            y = scnn.preacts(centroid, T)[depth]
            b = y - A @ centroid
            
            A = np.array(A)
            b = np.array(b)
        
            child.graph_from_polytope_cuts(cycle, A=A, b=b)
            self.children.append(child)

            for child in self.children:
                child.populate(scnn, T, depth=depth+1, maxdepth=maxdepth, db=db)



# some graph utils below
def _find_cycles(V, start_edge):
    '''
    Given a bidirectional graph and a starting edge find cycles from that edge
    '''
    
    edge_list_remove = [[v for v in start_edge]]
    
    ## if edge is a boundary edge
    if not V.ep['bnd'][start_edge] > 0:
        raise ValueError('start_edge must be a boundary edge')
    
    V.remove_edge(start_edge)
    
    out_cycles = []  
    
    for each_edge in edge_list_remove:
        
        remove_q = []
        
        vertices = []
        vertex_id = []
        for v in each_edge:
            vertices.append(v)
            vertex_id.append(V.vertex_index[v])
        
        ## if no way in and no way out
        if not (V.get_in_degrees([vertex_id[1]])[0]>1) and (V.get_out_degrees([vertex_id[0]])[0]>1):
            continue
                                                  
        if V.edge(*vertices) is None and V.edge(vertices[1],vertices[0]) is None:
            continue
      
        remove_q.append(V.edge(vertices[1],vertices[0])) # remove opposite path as well
        vs,es = topology.shortest_path(V,
                 source=vertices[0],
                 target=vertices[1],
                )
                            
        out_cycles.append([V.vertex_index[each] for each in vs])
   
        for e in es:
            v = [v for v in e]
            if V.ep['bnd'][e] > 0:
                remove_q.append(e)
                remove_q.append(V.edge(v[1],v[0]))
            else:
                remove_q.append(e)
                edge_list_remove.append(v)
        
        for each in remove_q:
            try:
                V.remove_edge(each)
            except:
                pass
                
    return out_cycles
        


def find_cycles_in_graph(G):
    '''
    Given a graph-tool graph, find the cycles present in it
    '''
    
    if G.num_edges() == 0:
        return []
    
    # deep copy
    V = gt.Graph(G)
    
    # tradeoff time complexity for space complexity
    V.set_fast_edge_removal()

    ## find boundary edge to start from
    for e in V.edges():
        if V.ep['bnd'][e] > 0:
            break
    
    if V.ep['bnd'][e] < 0:
        return []
    
    cycles = _find_cycles(V,e)
    
    cycles = [each for each in cycles if len(each)>1]
    
    return cycles
