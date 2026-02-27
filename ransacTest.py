import numpy as np
import json
import plyfile
from source.Model import Model
from source.Utilities import create_superquadric_from_param, initilize_params, graph_estimation, min_dist
import torch
import scipy
import matplotlib.pyplot as plt
import open3d as o3d
from tqdm import tqdm
import matplotlib.patches as patches
import sys
from itertools import product
from sklearn import metrics
import pandas as pd
import re
from tabulate import tabulate
import scipy
from source.graph_cut.build.MMAware import GC_MMA 
import os
import pickle
import copy
import time

#np.random.seed(42)


step_plot = 100
num_labels = 5


def read_PointCloud(path_code):
    with open("pathdict.json", "r") as handle:
        dict_input = json.load(handle)  

    
    path = dict_input[path_code]
    ply = plyfile.PlyData.read(path)
    ply = ply['vertex']
    if len(ply.properties) == 9:
        t = [[x, y, z] for x, y, z, nx, ny, nz, r, g, b in ply]
    elif len(ply.properties) == 6:
        t = [[x, y, z] for x, y, z, r, g, b in ply]
    elif len(ply.properties) == 3:
        t = [[x, y, z] for x, y, z in ply]

    pointcloud = np.asarray(t)
    #print(pointcloud.shape)
    return pointcloud

def computerot(param, complete = False):
    phi, theta, psi = param[5:8]
    rx = np.array([[1, 0, 0],
                  [0, np.cos(phi), -np.sin(phi)],
                  [0, np.sin(phi), np.cos(phi)]])
    ry = np.array([[np.cos(theta), 0, np.sin(theta)],
                  [0, 1, 0],
                  [-np.sin(theta), 0, np.cos(theta)]])
    rz = np.array([[np.cos(psi), -np.sin(psi), 0],
                  [np.sin(psi), np.cos(psi), 0],
                  [0, 0, 1]])
    r = rz @ ry @ rx
    #par = r.ravel()
    #nx, ox, ax, ny, oy, ay, nz, oz, az = par
    if not complete:
        return r
    else:
      return r, rx, ry, rz #nx, ox, ax, ny, oy, ay, nz, oz, 
    

def computeT(R, param ):
    
    px, py, pz = param[8:]
    
    t = np.array([px, py, pz, 1])
    R = np.array(R).reshape((3, 3))
    R = np.vstack((R, np.zeros((3))))
    T = np.vstack((R.T, t.T)).T
    return T

def f_superquadric_torch(data_row, parameters):
    #print(data_row)
    x, y, z = data_row.T
    a1, a2, a3, ep1, ep2 = parameters[:5]
    return \
        ((((x)**2 / a1**2) ** (1 / ep2) + ((y)**2 / a2**2) ** (1 / ep2)) ** (
            ep2 / ep1) + ((z)**2 / a3**2) ** (1 / ep1))#**(ep1)



def radialDist_torch(param, data):
    
    a1, a2, a3, ep1, ep2 = param[:5]
    T = computeT(computerot(param=param), param)
    T = torch.as_tensor(T)
    Tinv = torch.linalg.inv(T)
    data_omo = np.hstack([data, np.ones(data.shape[0]).reshape((-1,1))]).T
    #print('data homo', data_omo)
    data_canon = Tinv @ data_omo
    xs, ys, zs, uno = data_canon
    data_ok = torch.as_tensor(data_canon[:-1]).T
    #print(data_ok.shape)
    assert data_ok.shape[1] == 3
    normx = torch.linalg.vector_norm(data_ok, axis=1)
    assert normx.shape[0] == data_ok.shape[0]
    delta = torch.pow((1- (1/torch.pow(f_superquadric_torch(data_ok, param), ep1/2))), 2) # TODO: da chekare la formula

    #normx = np.sqrt(xs**2 + ys**2 + zs**2) #  np.linalg.norm(np.array([xs, ys, zs]))**2   #xs**2 + ys**2 + zs**2 #np.sqrt(xs**2 + ys**2 + zs**2)
    #delta = (1 - (1/np.sqrt(self.f_superquadric([xs, ys, zs])**(ep1))))**2
    res = torch.multiply(delta , torch.pow(normx, 2))#/self.x.shape[0]
    #print(res.shape)
    return res

def radial_dist_opt(param, data):
    res = radialDist_torch(param, data)
    return torch.mean(res)

def radial_dist_thr_opt(param, data, th):
    res = radialDist_torch(param, data)
    idx = np.where(res > th)[0]
    res[idx] = th
    return torch.mean(res)

def implicit_dist_opt(param, data):
    a1, a2, a3, ep1, ep2 = param[:5]
    T = computeT(computerot(param=param), param)
    T = torch.as_tensor(T)
    Tinv = torch.linalg.inv(T)
    data_omo = np.hstack([data, np.ones(data.shape[0]).reshape((-1,1))]).T
    #print('data homo', data_omo)
    data_canon = Tinv @ data_omo
    xs, ys, zs, uno = data_canon
    data_ok = torch.as_tensor(data_canon[:-1]).T
    #print(data_ok.shape)
    assert data_ok.shape[1] == 3
    #normx = torch.linalg.vector_norm(data_ok, axis=1)
    #assert normx.shape[0] == data_ok.shape[0]
    res = torch.abs(f_superquadric_torch(data_ok, param) - 1)

    return torch.linalg.norm(res)**2


def computeGCconsensus(residual, epsilon, graph, normalcoherence, **kwargs):
    inli = np.where(residual < epsilon)[0]
    #inliers = 
    firstTerm = len(residual) - len(inli)
    secondTerm = 0

    #for i, k in enumerate(graph.keys()):
    #    assert len(graph[k]) == len(normalcoherence[k]), i

    
    num_arcs = np.sum([ len(gr) for gr in graph.values()])

    for ii, res in enumerate(residual):
        neighi = graph[ii]
        if len(neighi) == 0:
            continue
        s = 0
        in1 = ii in inli
        
        for i_count_ne, ne in enumerate(neighi):
            in2 = ne in inli
            
            if in1 or in2:
                if in1 and in2: 
                    value = 0  # both inliers
                else:
                    value = normalcoherence[ii][i_count_ne] # differents
            else: 
                value = normalcoherence[ii][i_count_ne] * (1 - 0.5*(res + residual[ne])) # both outliers
            s += value
        secondTerm += s
    
    return firstTerm + (len(residual) / num_arcs) * secondTerm



def boundingBox(points):
    minpoi = np.min(points, axis=0)
    maxpoi = np.max(points, axis=0)

    assert maxpoi.shape == (3,)
    assert minpoi.shape == (3,)

    dimBB = np.abs(maxpoi - minpoi)

    return np.min(dimBB)



# def computeChamferDist(residual, theta_hat, in_pc, epsilon, **kwargs):

#     mask = np.abs(residual) < epsilon
#     cons = np.sum(residual[mask])
#     num_out = residual.shape[0] - np.sum(mask)
#     tempMod = Model(theta_hat, None, None, None, None, None, None, None, None, true_model = False)
#     bbmindim = boundingBox(in_pc)
#     norm_res = residual / bbmindim
#     try:
#         x, y, z = tempMod.createSuperquadric(num = 1000, arclen = 0.5)
#         pointsmodel = np.array([x, y, z]).T
#         leng = x.shape[0]
#         if leng > 400:
#             fps_samples_idx = fpsample.fps_sampling(pointsmodel, 300)
#             pointsmodel = pointsmodel[fps_samples_idx]
#         model_err = tempMod.primitive_to_pointcloud(pointsmodel, in_pc, epsilon)
#         model_err = model_err / bbmindim
#         mea = np.mean(model_err)
#     except:
#         #print('err chamfer')
#         mea = 10000
#     point_to_prim = np.mean(norm_res)
#     return point_to_prim + mea


# Tukey’s biweight loss
def computeMcons(residual, epsilon, **kwargs): 
    
    uu = residual / epsilon

    consP = np.asarray([(1 - u**2)**2 if u < 1 else 0 for u in uu  ])
    return np.sum(consP)



def computeConsensus(residual, epsilon, **kwargs):
    idx = np.where(residual <= epsilon)[0]
    return len(idx)

def galoransacPlus(pointcloud, residuals, graph, norCoh, threshold, first_cons_mod = None):

    i = 0
    terminate = False
    best_cons, best_model = first_cons_mod
    best_res = residuals



    while not terminate:

        # compute graph cut and obtain ref inliers i
        gc = GC_MMA(pointcloud.shape[0], graph)
    
        try:
            gc.normals_labelling_single_model(pointcloud.shape[0] * 10, residuals, threshold, 0.975, norCoh) 
        except:
            #print('error gc1')
            return None, None, None
        idxx = [x for x in range(pointcloud.shape[0]) if gc.inliers[x] == 1]
        #print('len gc1', len(idxx))
        if len(idxx) == 0:
            #print('no inl pre ransac')
            return None, None, None
        else:
            ref_inliers = pointcloud[idxx]
        
        # compute inner ransac obtaining theta, hat_inliers, cons i
        new_mod = None
        while new_mod is None:
            new_mod, new_cons  = ransacPlus(pointcloud, threshold, ' ', 50, inner=ref_inliers)
        new_residuals = np.sqrt(radialDist_torch(new_mod, pointcloud).numpy())

        # compare with prev cons

        if new_cons > best_cons:
            # update best
            best_cons = new_cons
            best_model = new_mod
            best_res = new_residuals
        else:
            terminate = True
            print('terminate', i, best_cons)
        
        i += 1
        if i > 5:
            terminate = True

    return best_model, best_cons, best_res



def galoransacGC(pointcloud, residuals, graph, norCoh, threshold, cons_func, isMin, first_cons_mod = None):
    i = 0
    terminate = False
    best_cons, best_model = first_cons_mod
    best_res = residuals
    count_optimization_in = 0


    while not terminate:
        #print('galos', i)

        # compute graph cut and obtain ref inliers i
        gc = GC_MMA(pointcloud.shape[0], graph)
    
        try:
            gc.normals_labelling_single_model(pointcloud.shape[0] * 10, residuals, threshold, 0.975, norCoh) 
        except:
            #print('error gc1')
            return None, None, None, count_optimization_in
        idxx = [x for x in range(pointcloud.shape[0]) if gc.inliers[x] == 1]
        #print('len gc1', len(idxx))
        if len(idxx) < 20:
            #print('no inl pre ransac')
            return None, None, None, count_optimization_in
        else:
            ref_inliers = pointcloud[idxx]

            #if len(ref_inliers) < 49 :
            #    return best_model, best_cons, best_res
        
        # compute inner ransac obtaining theta, hat_inliers, cons i
    
        #new_mod, new_cons  = ransacGC(pointcloud, threshold, ' ', 50, inner=ref_inliers, cons_func= cons_func,
        #                              graph=(graph, norCoh), isMin=isMin)
        count_optimization_in += 1
        new_mod, drun = ransac_vanilla(pointcloud, threshold, 'infopc', num_iteration=50,
                                             cons_func=cons_func, isMin=isMin, inner=ref_inliers)
        bcons_strike = drun['bestconsensus_strike']
        
        if len(bcons_strike) == 0:
            terminate = True
            continue
        b_it = bcons_strike[-1]
        new_cons = b_it['best_cons']
            
        new_residuals = np.sqrt(radialDist_torch(new_mod, pointcloud).numpy())

        # compare with prev cons

        if  compare_consensus(new_cons, best_cons, isMin=isMin):
            # update best
            best_cons = new_cons
            best_model = new_mod
            best_res = new_residuals
        else:
            terminate = True
        
        i += 1
        if i > 2:
            terminate = True

    return best_model, best_cons, best_res, count_optimization_in



def galoransac(pointcloud, residuals, graph, norCoh, threshold): # NO, NON USATA E NON DA USARE

    gc = GC_MMA(pointcloud.shape[0], graph)
    #gc.normals_labelling_single_model(pointcloud.shape[0] * 10, residuals, threshold, 0.975, norCoh) 
    
    try:
        gc.normals_labelling_single_model(pointcloud.shape[0] * 10, residuals, threshold, 0.975, norCoh) 
    except:
        #print('error gc1')
        return None, None, None
    idxx = [x for x in range(pointcloud.shape[0]) if gc.inliers[x] == 1]
    #print('len gc1', len(idxx))
    if len(idxx) == 0:
        #print('no inl pre ransac')
        return None, None, None
    else:
        ref_inliers = pointcloud[idxx]
    
    new_mod, _  = ransacGC(pointcloud, threshold, ' ', 50, inner=ref_inliers)
    new_residuals = np.sqrt(radialDist_torch(new_mod, pointcloud).numpy())

    gcran = GC_MMA(pointcloud.shape[0], graph)
    # gc.normals_labelling_single_model(pointcloud.shape[0] * 10, new_residuals, threshold, 0.975, norCoh) 
    
    try:
        gcran.normals_labelling_single_model(pointcloud.shape[0] * 10, new_residuals, threshold, 0.975, norCoh) 
    except:
        #print('error gc2')
        return None, None, None
    idxx = [x for x in range(pointcloud.shape[0]) if gcran.inliers[x] == 1]
    #print('len gc2', len(idxx))
    if len(idxx) == 0:
        #print('no inl post ransac')
        return None, None, None

    else:
        new_ref_inliers = pointcloud[idxx]

    bounds = [(0, None), (0, None), (0, None), (0.1, 2), (0.1, 2), (None, None), (None, None), (None, None), (None, None), (None, None), (None, None)]
    minimum = scipy.optimize.minimize(radial_dist_opt, new_mod, args=(new_ref_inliers,), method='L-BFGS-B', bounds=bounds)
    theta_hat = minimum['x']
    residuals = np.sqrt(radialDist_torch(theta_hat, pointcloud).numpy())
    new_consensus = 0 #(residuals, theta_hat, pointcloud, epsilon=threshold)
    return theta_hat, new_consensus, residuals



def ransacPlus(pointcloud, threshold, infopc, num_iteration, inner = None, graph = None):
    plot_flaf = False
    if graph is not None:
        graphpoint = graph[0]
        normalcoherence = graph[1]

    if inner is not None:
        control = False
        sampling_pods_mss = inner

    else:
        control= True
    dic_run = {}
    original = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pointcloud.astype("float64")))
    dic_run['consensus_strike'] = []
    dic_run['bestconsensus_strike'] = []
    bestconsensus_strike_vis = [(0, 0)]
    mss_strike = []
    consensus = 0
    best_model = None
    fig = None

    if not control:
        pbar = range(num_iteration)    
    else:
        pbar = range(num_iteration)    #tqdm(range(num_iteration), leave=True, desc=f'Ransac execution')

    for i in pbar:

        # sampling MSS and check coplanarity
        if control:
            idxs = np.random.randint(0, pointcloud.shape[0], 20)
            mss = pointcloud[idxs]
            # TODO check coplanarity and in case yes, throw away
        else:
            # sampling from pods of inliers points, inner ransac
            #print('check pods', sampling_pods_mss.shape)
            idxs = np.random.randint(0, sampling_pods_mss.shape[0], 20)
            mss = sampling_pods_mss[idxs]
            # TODO check coplanarity and in case yes, throw away

        # fit model on mss
        x, y, z = mss.T
        initial_params, _ = initilize_params(x, y, z)
        bounds = [(0, None), (0, None), (0, None), (0.1, 2), (0.1, 2), (None, None), (None, None), (None, None), (None, None), (None, None), (None, None)]
        minimum = scipy.optimize.minimize(radial_dist_opt, initial_params, args=(mss,), method='L-BFGS-B', bounds=bounds)
        theta = minimum['x']
        residuals = np.sqrt(radialDist_torch(theta, pointcloud).numpy())
        #print(type(residuals))
        # compute and update consensus
        new_consensus = computeConsensus(residuals, threshold)
        if new_consensus < 50:
            continue
        
        dic_run['consensus_strike'].append(new_consensus)
        if fig is None and control and plot_flaf:
            fig = plt.figure()
            ax, axbest = fig.subplots(1,2, sharex=True, sharey=True)   
            fig.supxlabel('# iterations')         
            fig.supylabel('Chamfer Distance')     
            fig.suptitle(f'{infopc[0]}_ripetition {infopc[1]}')    
        
        if control and plot_flaf:
            ax.plot(dic_run['consensus_strike'], color='orange', linestyle='-')
            ax.set_title(f'chamfer distance error it{i}')
            axbest.set_title(f'best chamfer distance it{i}')
        
        
        if new_consensus > consensus:

            if  not control:
                consensus = new_consensus
                bestconsensus_strike_vis.append((i, consensus))
                bcs = {'it': i, 'best_cons': consensus, 'model_param': theta.tolist(), 'mss': idxs.tolist(), 'res': residuals.tolist()}
                dic_run['bestconsensus_strike'].append(bcs)
                best_model = theta
            else:   
                #ref_best_model , ref_cons, ref_residuals = galoransac(pointcloud, residuals, graphpoint, normalcoherence, threshold)
                ref_best_model , ref_cons, ref_residuals = galoransacPlus(pointcloud, residuals, graphpoint, normalcoherence, threshold, first_cons_mod=(new_consensus, theta))
                if ref_best_model is None:
                    bestconsensus_strike_vis.append((i, consensus))
                    if control and plot_flaf:
                        axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
                    continue
                #assert ref_cons < consensus, f'new cons {ref_cons} maggiore di old cons {consensus}'
                if ref_cons > consensus:
                    consensus = ref_cons
                    best_model = ref_best_model
                    bcs = {'it': i, 'best_cons': consensus, 'model_param': best_model.tolist(), 'mss': idxs.tolist(), 'res': ref_residuals.tolist()}
                    dic_run['bestconsensus_strike'].append(bcs)
                    dic_run['consensus_strike'][-1] = consensus
                    if plot_flaf:
                        axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
                else:
                    bestconsensus_strike_vis.append((i, consensus))
                    if control and plot_flaf:
                        axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
                
            #x, y, z = create_superquadric_from_param(best_model, 1000, 0.1)
            #hat_pc = np.asarray([x, y, z]).T
            #temp_pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(hat_pc.astype("float64")))
            
            #temp_pc = temp_pc.farthest_point_down_sample(500).paint_uniform_color([1,0,0])

            #temp_pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=10, max_nn=100))
            #temp_pc.orient_normals_consistent_tangent_plane(100)
            #mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(temp_pc, depth=9)
            #mat = o3d.visualization.rendering.MaterialRecord()
            #mat.shader = "defaultLitTransparency"
            #mat.base_color = [1, 69/255, 0, 0.5]
            #o3d.visualization.draw([pointcloud,  {'name': 'hat_model', 'geometry': mesh, 'material': mat}])
            #o3d.visualization.draw([original,  temp_pc])
        else:
            bestconsensus_strike_vis.append((i, consensus))
            if control and plot_flaf:
                axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
        if control:
            pass
            #plt.pause(0.1)
    
    #ax.plot(dic_run['consensus_strike'], color='orange', linestyle='-')
    #axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
    #plt.savefig(f'testRansacPlot/plot_ransac_chamfer_{infopc[0]}_ripe{infopc[1]}.png')
    if control:
        #plt.savefig('provaplotranGC')
        #plt.close()
        return best_model, dic_run
    else:
        return best_model, consensus


def compare_consensus(new_cons, old_cons, isMin = True):

    if isMin:
        return new_cons < old_cons
    else:
        return new_cons > old_cons


def innerLO(pointcloud, infopc, threshold, cons_func, isMin, idxs, bconsensus, best_model):
    terminate = False
    i = 0
    while not terminate:
        b_mod, drun = ransac_vanilla(pointcloud, threshold, infopc, num_iteration=50,
                                     cons_func=cons_func, isMin=isMin, inner=new_inliers)
        bcons_strike = drun['bestconsensus_strike']
        if len(bcons_strike) == 0:
            
            terminate = True
        else:
            b_it = bcons_strike[-1]
            n_bestcons = b_it['best_cons']
            n_besttheta = b_mod
            if compare_consensus(n_bestcons, new_consensus, isMin):
                new_consensus = n_bestcons
                theta = n_besttheta
                residuals = np.array(b_it['res'])
                new_inliers = np.where(residuals <= threshold)[0]
                new_inliers = pointcloud[new_inliers]
            else:
                bconsensus = new_consensus
                best_model = theta
                terminate = True
        i += 1
        if i > 2:
            terminate = True
    bcs = {'it': i, 'best_cons': bconsensus, 'model_param': best_model.tolist(), 'mss': idxs.tolist(), 'res': residuals.tolist()}
    return bcs

def inneransacomb(pointcloud, threshod, inner, num_iteration, cons_func, isMin, graph):

    dic_run = {}
    dic_run['consensus_strike'] = []
    dic_run['bestconsensus_strike'] = []
    best_model = None

    if isMin:
        bconsensus = np.inf
    else:
        bconsensus = 0

    # qua GC optimization

    for i in range(num_iteration):
        mss, idxs = samplingPatch

def ransac_LO(pointcloud, threshold, infopc, num_iteration, cons_func, isMin, **kwargs):
    ransac_timeStart = time.time() 
    count_optimization_ = 0
    max_opt = 0
    dic_run = {}
    dic_run['consensus_strike'] = []
    dic_run['bestconsensus_strike'] = []
    best_model = None

    if isMin:
        bconsensus = np.inf
    else:
        bconsensus = 0

    for i in range(num_iteration):

        # extract random mss from points
        #idxs = np.random.randint(0, pointcloud.shape[0], 20)
        #mss = pointcloud[idxs]
        mss, idxs = samplingPatch(pointcloud, 20)

        
        # build a model from mss
        x, y, z = mss.T
        initial_params, _ = initilize_params(x, y, z)
        bounds = [(0, None), (0, None), (0, None), (0.1, 2), (0.1, 2), (None, None), (None, None), (None, None), (None, None), (None, None), (None, None)]
        minimum = scipy.optimize.minimize(radial_dist_opt, initial_params, args=(mss,), method='L-BFGS-B', bounds=bounds)
        theta = minimum['x']

        residuals = np.sqrt(radialDist_torch(theta, pointcloud).numpy())

        new_consensus = cons_func(residual= residuals, epsilon= threshold,theta_hat= theta, in_pc=pointcloud)
        new_inliers = np.where(residuals <= threshold)[0]
        new_inliers = pointcloud[new_inliers]
        dic_run['consensus_strike'].append(new_consensus)
        if not isMin:
            if new_consensus < 25:
                continue
        


        bres = residuals
        if compare_consensus(new_consensus, bconsensus, isMin):    # new best cons
            terminate = False
            i = 0
            while not terminate:
                count_optimization_ += 1
                b_mod, drun = ransac_vanilla(pointcloud, threshold, infopc, num_iteration=50,
                                             cons_func=cons_func, isMin=isMin, inner=new_inliers)
                bcons_strike = drun['bestconsensus_strike']
                if len(bcons_strike) == 0:
                    bconsensus = new_consensus
                    best_model = theta
                    terminate = True
                else:
                    b_it = bcons_strike[-1]
                    n_bestcons = b_it['best_cons']
                    n_besttheta = b_mod
                    if compare_consensus(n_bestcons, new_consensus, isMin):
                        new_consensus = n_bestcons
                        theta = n_besttheta
                        residuals = np.sqrt(radialDist_torch(b_mod, pointcloud).numpy())  #np.array(b_it['res'])
                        new_inliers = np.where(residuals <= threshold)[0]
                        new_inliers = pointcloud[new_inliers]
                        bres = residuals

                    else:
                        bconsensus = new_consensus
                        best_model = theta
                        terminate = True
                i += 1
                if i > 2:
                    terminate = True
            max_opt = np.max([max_opt, i])
            bcs = {'it': i, 'best_cons': bconsensus, 'model_param': theta.tolist(), 
                   'mss': idxs.tolist(), 'res': bres.tolist(), 'max_opt': int(max_opt)}
            dic_run['bestconsensus_strike'].append(bcs)

    dic_run['ranTime'] = time.time() - ransac_timeStart
    dic_run['countOPT'] = count_optimization_

    return best_model, dic_run


def plot_random_mod(pointcloud, model_param, iteration):

    points =  o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pointcloud.astype("float64")))

    x, y, z = create_superquadric_from_param(model_param, 1000, 0.2)
    
    mod = np.asarray([x, y, z]).T
    
    vis_mod_new = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(mod.astype("float64")))
    
    vis_mod_new = vis_mod_new.farthest_point_down_sample(800).paint_uniform_color([1, 0, 0])

    width, height = 800, 600
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)

    # Add geometry into the scene
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLit"
    renderer.scene.add_geometry("pointcloud", points, material)
    renderer.scene.add_geometry("model", vis_mod_new, material)

    # Set camera (you can customize)
    renderer.scene.camera.look_at(
        center=[0, 0, 0],
        eye=[2, 2, 2],
        up=[0, 0, 1]
    )

    # Render to image
    img = renderer.render_to_image()

    # Save result
    o3d.io.write_image(f"scene_{iteration}.png", img)


    





def ransac_vanilla(pointcloud, threshold, infopc, num_iteration, cons_func, isMin, inner = None, **kwargs):
    
    dic_run = {}
    dic_run['consensus_strike'] = []
    dic_run['bestconsensus_strike'] = []
    best_model = None
    
    if isMin:
        bconsensus = np.inf
    else:
        bconsensus = 0
    if inner is not None:
        samplingpods = inner
        flag_inner = True
    else:
        flag_inner = False


    for i in range(num_iteration):

        # extract random mss from points
        #idxs = np.random.randint(0, pointcloud.shape[0], 20)
        #mss = pointcloud[idxs]
        if flag_inner:
            mss, idxs = samplingPatch(samplingpods, 20)

        else:
            mss, idxs = samplingPatch(pointcloud, 20)

        
        # build a model from mss
        x, y, z = mss.T
        initial_params, _ = initilize_params(x, y, z)
        bounds = [(0, None), (0, None), (0, None), (0.1, 2), (0.1, 2), (None, None), (None, None), (None, None), (None, None), (None, None), (None, None)]
        minimum = scipy.optimize.minimize(radial_dist_opt, initial_params, args=(mss,), method='L-BFGS-B', bounds=bounds)
        theta = minimum['x']

        #plot_random_mod(pointcloud, theta, i)

        residuals = np.sqrt(radialDist_torch(theta, pointcloud).numpy())

        new_consensus = cons_func(residual= residuals, epsilon= threshold,theta_hat= theta, in_pc=pointcloud)
        dic_run['consensus_strike'].append(new_consensus)
        if not isMin:
            if new_consensus < 25:
                continue
        


        if compare_consensus(new_consensus, bconsensus, isMin):    # new best cons

            bconsensus = new_consensus
            best_model = theta
            bcs = {'it': i, 'best_cons': bconsensus, 'model_param': theta.tolist(), 'mss': idxs.tolist(), 'res': residuals.tolist()}
            dic_run['bestconsensus_strike'].append(bcs)

    return best_model, dic_run


def samplingPatch(points, tot_points):
    # we try 10 path of 2 points
    num_path = 10
    poiXpatch = tot_points // num_path
    idxs = np.random.randint(0, points.shape[0], num_path)
    Patches = []
    idxPatches = []
    # per ogni centroide della patch, trovare i poiXpatch
    for idx in idxs:
        p = points[idx]
        dists = min_dist(p, points, min=False)
        sortedindx = np.argsort(dists) # il primo sarà il punto stesso, con dist = 0
        idxPatch = sortedindx[:poiXpatch]
        idxPatches.append(idxPatch)
        Patches.append(points[idxPatch])
    
    mss = np.vstack(Patches)
    mssidx = np.concatenate(idxPatches)
    assert mss.shape == (tot_points, 3), print(mss.shape)
    return mss, mssidx


def combRun(pointcloud, threshold, infopc, num_iteration, cons_func, isMin, normals_pointcloud, **kwargs):

    graph, norCoh = graph_estimation(pointcloud, normals_pointcloud)

    dic_run = {}
    dic_run['consensus_strike'] = []
    dic_run['bestconsensus_strike'] = []
    best_model = None

    if isMin:
        bconsensus = np.inf
    else:
        bconsensus = 0

    for i in range(num_iteration):

        mss, idxs = samplingPatch(pointcloud, 20)

        # build a model from mss
        x, y, z = mss.T
        initial_params, _ = initilize_params(x, y, z)
        bounds = [(0, None), (0, None), (0, None), (0.1, 2), (0.1, 2), (None, None), (None, None), (None, None), (None, None), (None, None), (None, None)]
        minimum = scipy.optimize.minimize(radial_dist_opt, initial_params, args=(mss,), method='L-BFGS-B', bounds=bounds)
        theta = minimum['x']

        residuals = np.sqrt(radialDist_torch(theta, pointcloud).numpy())

        new_consensus = cons_func(residual= residuals, epsilon= threshold,theta_hat= theta, in_pc=pointcloud)
        new_inliers = np.where(residuals <= threshold)[0]
        new_inliers = pointcloud[new_inliers]
        dic_run['consensus_strike'].append(new_consensus)
        if not isMin:
            if new_consensus < 25:
                continue
        


        if compare_consensus(new_consensus, bconsensus, isMin):    # new best cons
            
            bcs = innerLO(pointcloud, infopc, threshold, cons_func, isMin, idxs, new_consensus, theta)
            ref_best_model , ref_cons, ref_residuals = galoransacGC(pointcloud, residuals, graph, norCoh,
                                                                         threshold, first_cons_mod=(new_consensus, theta),
                                                                         cons_func=cons_func, isMin=isMin)
            dic_run['bestconsensus_strike'].append(bcs)

    return best_model, dic_run


def ransacGCsimpy(pointcloud, threshold, infopc, num_iteration, cons_func, isMin, inner = None, graph = None):
    ransac_timeStart = time.time() 
    count_optimization_ = 0
    max_opt = 0
    graphpoint = graph[0]
    normalcoherence = graph[1]
    dic_run = {}
    dic_run['consensus_strike'] = []
    dic_run['bestconsensus_strike'] = []
    best_model = None

    if isMin:
        bconsensus = np.inf
    else:
        bconsensus = 0

    for i in range(num_iteration):
        mss, idxs = samplingPatch(pointcloud, 20)

        
        # build a model from mss
        x, y, z = mss.T
        initial_params, _ = initilize_params(x, y, z)
        bounds = [(0, None), (0, None), (0, None), (0.1, 2), (0.1, 2), (None, None), (None, None), (None, None), (None, None), (None, None), (None, None)]
        minimum = scipy.optimize.minimize(radial_dist_opt, initial_params, args=(mss,), method='L-BFGS-B', bounds=bounds)
        theta = minimum['x']

        residuals = np.sqrt(radialDist_torch(theta, pointcloud).numpy())

        new_consensus = cons_func(residual= residuals, epsilon= threshold,theta_hat= theta, in_pc=pointcloud)
        new_inliers = np.where(residuals <= threshold)[0]
        new_inliers = pointcloud[new_inliers]
        dic_run['consensus_strike'].append(new_consensus)
        if not isMin:
            if new_consensus < 25:
                continue
       
        bres = residuals

        if compare_consensus(new_consensus, bconsensus, isMin):    # new best cons
            terminate = False
            i = 0
            while not terminate:
                count_optimization_ += 1
                gc = GC_MMA(pointcloud.shape[0], graphpoint)
    
                try:
                    gc.normals_labelling_single_model(pointcloud.shape[0] * 10, bres, threshold, 0.975, normalcoherence) 
                except:
                    terminate = True
                    best_model = theta
                    bconsensus = new_consensus
                    continue
                idxx = [x for x in range(pointcloud.shape[0]) if gc.inliers[x] == 1]
                ref_inliers = pointcloud[idxx]

                b_mod, drun = ransac_vanilla(pointcloud, threshold, infopc, num_iteration=50,
                                             cons_func=cons_func, isMin=isMin, inner=ref_inliers)
                bcons_strike = drun['bestconsensus_strike']
                if len(bcons_strike) == 0:
                    bconsensus = new_consensus
                    best_model = theta
                    terminate = True
                else:
                    b_it = bcons_strike[-1]
                    n_bestcons = b_it['best_cons']
                    n_besttheta = b_mod
                    if compare_consensus(n_bestcons, new_consensus, isMin):
                        new_consensus = n_bestcons
                        theta = n_besttheta
                        residuals = np.sqrt(radialDist_torch(b_mod, pointcloud).numpy())
                        new_inliers = np.where(residuals <= threshold)[0]
                        new_inliers = pointcloud[new_inliers]
                        bres = residuals

                    else:
                        bconsensus = new_consensus
                        best_model = theta
                        terminate = True
                i += 1
                if i > 2:
                    terminate = True
            max_opt = np.max([max_opt, i])
            bcs = {'it': i, 'best_cons': bconsensus, 'model_param': theta.tolist(), 
                   'mss': idxs.tolist(), 'res': bres.tolist(), 'max_opt': int(max_opt)}
            dic_run['bestconsensus_strike'].append(bcs)

    dic_run['ranTime'] = time.time() - ransac_timeStart
    dic_run['countOPT'] = count_optimization_

    return best_model, dic_run






def ransacGC(pointcloud, threshold, infopc, num_iteration, cons_func, isMin, inner = None, graph = None):
    #print('start ransac')
    ransac_timeStart = time.time() 
    count_optimization_ = 0
    max_opt = 0
    plot_flaf = False
    if graph is not None:
        graphpoint = graph[0]
        normalcoherence = graph[1]

    if inner is not None:
        control = False
        sampling_pods_mss = inner

    else:
        control= True
    dic_run = {}
    original = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pointcloud.astype("float64")))
    dic_run['consensus_strike'] = []
    dic_run['bestconsensus_strike'] = []
    bestconsensus_strike_vis = [(0, np.inf)]
    mss_strike = []
    if isMin:
        consensus = np.inf
    else:
        consensus = 0
    best_model = None
    fig = None

    if not control:
        pbar = range(num_iteration)    
    else:
        pbar = range(num_iteration)    #tqdm(range(num_iteration), leave=True, desc=f'Ransac execution')

    for i in pbar:

        # sampling MSS and check coplanarity
        if control:
            #idxs = np.random.randint(0, pointcloud.shape[0], 20)
            #mss = pointcloud[idxs]
            mss, idxs = samplingPatch(pointcloud, 20)
            # TODO check coplanarity and in case yes, throw away
        else:
            # sampling from pods of inliers points, inner ransac
            #print('check pods', sampling_pods_mss.shape)
            #idxs = np.random.randint(0, sampling_pods_mss.shape[0], 20)
            #mss = sampling_pods_mss[idxs]
            mss, idxs = samplingPatch(sampling_pods_mss, 20)
            # TODO check coplanarity and in case yes, throw away

        # fit model on mss
        x, y, z = mss.T
        initial_params, _ = initilize_params(x, y, z)
        bounds = [(0, None), (0, None), (0, None), (0.1, 2), (0.1, 2), (None, None), (None, None), (None, None), (None, None), (None, None), (None, None)]
        minimum = scipy.optimize.minimize(radial_dist_opt, initial_params, args=(mss,), method='L-BFGS-B', bounds=bounds)
        theta = minimum['x']
        residuals = np.sqrt(radialDist_torch(theta, pointcloud).numpy())
        #print(type(residuals))
        # compute and update consensus
        new_consensus = cons_func(residual= residuals, epsilon= threshold,
                                  theta_hat= theta, in_pc=pointcloud,
                                  graph = graphpoint, normalcoherence= normalcoherence)

        #if new_consensus >= 10000:
        #    if len(dic_run['consensus_strike']) != 0:                
        #        prev_cons = dic_run['consensus_strike'][-1]
        #        new_consensus = (1 + 0.001) * prev_cons 
        dic_run['consensus_strike'].append(new_consensus)
        if not isMin:
            if new_consensus < 15:
                #print('ehi')
                continue
        if fig is None and control and plot_flaf:
            fig = plt.figure()
            ax, axbest = fig.subplots(1,2, sharex=True, sharey=True)   
            fig.supxlabel('# iterations')         
            fig.supylabel('Chamfer Distance')     
            fig.suptitle(f'{infopc[0]}_ripetition {infopc[1]}')    
        
        if control and plot_flaf:
            ax.plot(dic_run['consensus_strike'], color='orange', linestyle='-')
            ax.set_title(f'chamfer distance error it{i}')
            axbest.set_title(f'best chamfer distance it{i}')
        if compare_consensus(new_consensus , consensus, isMin):

            if  not control:
                consensus = new_consensus
                bestconsensus_strike_vis.append((i, consensus))
                bcs = {'it': i, 'best_cons': consensus, 'model_param': theta.tolist(), 'mss': idxs.tolist(), 'res': residuals.tolist()}
                dic_run['bestconsensus_strike'].append(bcs)
                best_model = theta
            else:   
                #ref_best_model , ref_cons, ref_residuals = galoransac(pointcloud, residuals, graphpoint, normalcoherence, threshold)
                ref_best_model , ref_cons, ref_residuals, optit = galoransacGC(pointcloud, residuals, graphpoint, normalcoherence,
                                                                         threshold, first_cons_mod=(new_consensus, theta),
                                                                       cons_func=cons_func, isMin=isMin)
                count_optimization_ = count_optimization_ + optit
                max_opt = np.max([max_opt, optit])
                if ref_best_model is None:
                    bestconsensus_strike_vis.append((i, consensus))
                    if control and plot_flaf:
                        axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
                    continue
                #assert ref_cons < consensus, f'new cons {ref_cons} maggiore di old cons {consensus}'
                if compare_consensus(ref_cons, consensus, isMin):
                    consensus = ref_cons
                    best_model = ref_best_model
                    bcs = {'it': i, 'best_cons': consensus, 'model_param': best_model.tolist(), 'mss': idxs.tolist(), 'res': ref_residuals.tolist(),
                           'max_opt': int(max_opt)}
                    dic_run['bestconsensus_strike'].append(bcs)
                    dic_run['consensus_strike'][-1] = consensus
                    if plot_flaf:
                        axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
                else:
                    bestconsensus_strike_vis.append((i, consensus))
                    if control and plot_flaf:
                        axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
                
            #x, y, z = create_superquadric_from_param(best_model, 1000, 0.1)
            #hat_pc = np.asarray([x, y, z]).T
            #temp_pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(hat_pc.astype("float64")))
            
            #temp_pc = temp_pc.farthest_point_down_sample(500).paint_uniform_color([1,0,0])

            #temp_pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=10, max_nn=100))
            #temp_pc.orient_normals_consistent_tangent_plane(100)
            #mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(temp_pc, depth=9)
            #mat = o3d.visualization.rendering.MaterialRecord()
            #mat.shader = "defaultLitTransparency"
            #mat.base_color = [1, 69/255, 0, 0.5]
            #o3d.visualization.draw([pointcloud,  {'name': 'hat_model', 'geometry': mesh, 'material': mat}])
            #o3d.visualization.draw([original,  temp_pc])
        else:
            bestconsensus_strike_vis.append((i, consensus))
            if control and plot_flaf:
                axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
        if control:
            pass
            #plt.pause(0.1)
    
    #ax.plot(dic_run['consensus_strike'], color='orange', linestyle='-')
    #axbest.plot([b[0] for b in bestconsensus_strike_vis], [b[1] for b in bestconsensus_strike_vis], color='red', linestyle='-')
    #plt.savefig(f'testRansacPlot/plot_ransac_chamfer_{infopc[0]}_ripe{infopc[1]}.png')
    dic_run['ranTime'] = time.time() - ransac_timeStart
    dic_run['countOPT'] = count_optimization_
    
    if control:
        #plt.savefig('provaplotranGC')
        #plt.close()
        return best_model, dic_run
    else:
        return best_model, consensus

def found_bests(besthatlist):
    bestsit = []
    bestscons = []
    best_res = []
    iteration_id = [bhdict['it'] for il, bhdict in enumerate(besthatlist)]
    print('it id', iteration_id)
    #print(iteration_id)
    iteration_id_idx = [il for il, bhdict in enumerate(besthatlist)]
    #print(iteration_id_idx)
    ticks = []
    for ii in range(1, num_labels+1):
        ticks.append(step_plot*ii)
        idx = np.where(np.asarray(iteration_id) <= step_plot * ii)[0] # list index iteration_id below th
        idx = np.max(idx) # index max iteration_id under th
        idx = iteration_id_idx[idx] # index of besthatlist
        value = besthatlist[idx]['it']
        bestsit.append(value)
        bestscons.append(besthatlist[idx]['best_cons'])
        best_res.append(besthatlist[idx]['res'])
    
    return bestsit, bestscons, best_res, ticks, np.asarray(iteration_id)




def create_path(changes):

    x_val = [int(i) for i  in range(500)]
    y_val = np.asarray([0  for i  in range(500)])
    for i in range(0, changes.shape[0], 1):
        y_val[x_val >= changes[i]] = changes[i]
    return x_val, y_val


def missClass(best_res):
    # deve uscirne una matrice (rip x num_pc) x 4 [num "cluster"]. 
    # La lista di input deve avere quelle dimensioni, ogni elemento è una tupla con vettore di residui e threshold usata
    res_mat = []
    for best_run, thr, labels in best_res:  # labels, 1 in, -1 out
        assert len(best_run) == num_labels
        miss_values = []
        for best in best_run:
            best = np.asarray(best)
            pred = - np.ones_like(best)
            mask = best <= thr
            pred[mask] = 1
            loss = metrics.hamming_loss(labels, pred)
            miss_values.append(loss)
        res_mat.append(miss_values)
    
    return np.vstack(res_mat)

def count_on_traces(traces, labels):
    counts = np.zeros_like(labels)
    sum = 0.0
    cum_freq = np.zeros_like(labels, dtype='float64')
    tot_num_traces = traces.shape[0]
    # per ogni traccia
    for tr in traces:
        # prendere il modello migliore che arriva alla fine (il max)
        mx = np.max(tr)
        # controllare in quale "label" appartiene
        for i, l in enumerate(labels):
            if min(mx, l) == mx:
                counts[i] += 1
                mx = labels[-1] + 1
    f_counts = counts / tot_num_traces
    for i, fc in enumerate(f_counts):
        sum = sum + fc
        cum_freq[i] = sum
    d_df = {'labels': labels, 'freq': f_counts, 'cum_freq' : cum_freq}
    df = pd.DataFrame(d_df)
    #print(df.head())
    return df


    

def plot_result(input_pointcloud, title = 'dc', type_vis = 'chamf'):
    print(title)
    plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Helvetica"
    })
    
    plot_best_it = {}

    with open('../resultsRansacExp.json', 'r') as fp:
        data_dict = json.load(fp)
    #print(data_dict.keys())
    
    lentrial = len(data_dict[input_pointcloud[0]][0]['consensus_strike'])
    #print(lentrial)
    best_cons = []
    best_it = []
    best_res = []
    best_trace = []
    for inppc in input_pointcloud:
        spli = inppc.split('_')
        sigma_noise = np.sqrt(float(spli[-2]))
        if sigma_noise == 0.0:
            threshold = 0.1
        else:
            threshold = 2 * sigma_noise
        labels = np.load(f'data/synt_singlemodel_final/labels_{inppc}.npy')
        data_single = data_dict[inppc] #  lista di "dict_run" con info su una singolo ransac
        for i in range(len(data_single)):
            #print('run ', i)
            di_run = data_single[i] # quindi informazione su tutto il run
            #print(di_run['consensus_strike'])
            bit, bcon, bres, ticks, btrace = found_bests(di_run['bestconsensus_strike'])
            #print(bit, bcon)
            best_cons.append(bcon)
            best_it.append(bit)
            best_res.append((bres, threshold, labels))
            best_trace.append(btrace)

    best_cons = np.vstack(best_cons)
    best_it = np.vstack(best_it)
    best_res = missClass(best_res)
    #print(best_it.shape)
    #print(best_res.shape)
    assert best_cons.shape == best_it.shape == best_res.shape

    fig, axs = plt.subplots(1,3, figsize=(16,9))
    #fig.suptitle('ransac results x max iterations')
    props = dict(boxstyle= 'round', facecolor='grey', alpha=0.15)
    #axs[0].text(-0.5,1.1, input_pointcloud, transform=axs[0].transAxes, fontsize=12, verticalalignment='top', bbox=props)
    axs[0].set_xlabel('number of total iterations')

    if type_vis == 'chamf':
        axs[0].boxplot(best_cons, tick_labels = ticks)
        axs[0].set_title('consensus of best model')
        axs[0].set_ylabel('chamfer distance')
    else:
        axs[0].boxplot(best_res, tick_labels = ticks)
        axs[0].set_title('miss classification error of best model')
        axs[0].set_ylabel('miss classification error')
        axs[0].set_ylim(0,1)


    axs[1].boxplot(best_it, tick_labels = ticks)
    axs[1].set_xlabel('number of total iterations')
    axs[1].set_ylabel('iteration when best model is found')
    axs[1].set_title('iteration of best model wrt max iterations')
    
    axs[2].set_xlabel('number of total iterations')
    axs[2].set_ylabel('path of so-far-best models')
    for i in range(len(best_trace)):
        xx, yy = create_path(best_trace[i])
        axs[2].plot(xx, yy)#, linestyle='-')

    axs[2].set_xticks(ticks)
    axs[2].set_title('iteration of best model wrt max iterations')
    edgcolors = ['orange', 'r', 'b', 'g', 'purple']
    for i, tk in enumerate(ticks):
        rec = patches.Rectangle((0, 0), tk, tk, linewidth=1, edgecolor=edgcolors[i], facecolor='none', ls='--')
        rec1 = patches.Rectangle((0, 0), i+1, tk, linewidth=1, edgecolor=edgcolors[i], facecolor='none', ls='--')
        axs[2].add_patch(rec)
        axs[1].add_patch(rec1)

    df_c = count_on_traces(best_it, ticks)
    print(tabulate(df_c, headers='keys', tablefmt='psql', showindex=False))
    plt.tight_layout()
    #plt.show()
    plt.savefig(f'/home/andreaf/Desktop/tesi/plot_numItert_tot/{title}')



            
def offline_aggr_json():
    with open('resultsRansacGCExp3.json', 'r') as fp:
        data_dict_first = json.load(fp)
    with open('resultsRansacGCExp4.json', 'r') as fp:
        data_dict_new = json.load(fp)

    data_dict_first.update(data_dict_new)

    with open('nuovioutresultsRansacGCExp.json', 'w') as fp:
        json.dump(data_dict_first, fp, indent = 2)
    


def make_plots():
    input_pointcloud = [f'supersingle{i}_{ep}_{lv}' for i, ep, lv in product([0, 3, 4], [0], [0])]
    plot_result(input_pointcloud, title='only_clean.png')
    plot_result(input_pointcloud, title='only_clean_miss.png', type_vis='diocane')
    input_pointcloud = [f'supersingle{i}_{ep}_{lv}' for i, ep, lv in product([0, 3, 4], [0.1, 0.2, 0.3, 0.4], [0])]
    plot_result(input_pointcloud, title='only_pertur.png')
    plot_result(input_pointcloud, title='only_pertur_miss.png', type_vis='diocane')
    input_pointcloud = [f'supersingle{i}_{ep}_{lv}' for i, ep, lv in product([0, 3, 4], [0], [ 0.2, 0.4, 0.6])]
    plot_result(input_pointcloud, title='only_outl.png')
    plot_result(input_pointcloud, title='only_outl_miss.png', type_vis='diocane')
    input_pointcloud = [f'supersingle{i}_{ep}_{lv}' for i, ep, lv in product([0, 3, 4], [ 0.1, 0.2, 0.3, 0.4], [0.2, 0.4, 0.6])]
    plot_result(input_pointcloud, title='pertur_outl.png')
    plot_result(input_pointcloud, title='pertur_outl_plot_flafmiss.png', type_vis='diocane')
    input_pointcloud = [f'supersingle{i}_{ep}_{lv}' for i, ep, lv in product([0, 3, 4], [0, 0.1, 0.2, 0.3, 0.4], [0, 0.2, 0.4, 0.6])]
    plot_result(input_pointcloud, title='all.png')
    plot_result(input_pointcloud, title='all_miss.png', type_vis='diocane')


def line_plots_extrcdata(pathjson, noises, outliers, typex = 'Perturbative Noise'):
    if typex == 'Perturbative Noise':
        control_type = True
        dic_plot = {str(k): {"bit": [], 'bcon': [], 'bres': []} for k in noises}
        dic_plot_cf = {str(k): [] for k in noises}
    elif typex == 'Outlier injection':
        control_type = False
        dic_plot = {str(k): {"bit": [], 'bcon': [], 'bres': []} for k in outliers}
        dic_plot_cf = {str(k): [] for k in outliers}

    with open(pathjson, 'r') as fp:
        data_dict = json.load(fp)
    
    pc_names = list(data_dict.keys())
    print(pc_names)
    for pcn in pc_names:
        _, nois_pc, outs_pc = pcn.split('_')
        if (float(nois_pc) in noises) and (float(outs_pc) in outliers):
            dict_run = data_dict[pcn]
            #print(len(dict_run))
            sgldict = dict_run[0]
            #print(sgldict.keys())
            #print(sgldict["bestconsensus_strike"][0].keys())
            #print(sgldict["consensus_strike"][0].keys())
            for cur_run in dict_run:
                iteration_id = [bhdict['it'] for il, bhdict in enumerate(cur_run["bestconsensus_strike"])]
                best_id = np.max(iteration_id)
                cons = cur_run["bestconsensus_strike"][-1]["best_cons"]
                res = cur_run["bestconsensus_strike"][-1]["res"]
                #print(best_id, cons)
                if control_type:
                    dic_plot[nois_pc]["bit"].append(best_id)
                    dic_plot[nois_pc]["bcon"].append(cons)
                    dic_plot[nois_pc]["bres"].append(res)
                    dic_plot_cf[nois_pc].append(cons)
                else:
                    dic_plot[outs_pc]["bit"].append(best_id)
                    dic_plot[outs_pc]["bcon"].append(cons)
                    dic_plot[outs_pc]["bres"].append(res)
                    dic_plot_cf[outs_pc].append(cons)
                
    prepdata = [val for ky, val in dic_plot_cf.items()]
    prepdata_mean = [np.median(val) for ky, val in dic_plot_cf.items()]
    return prepdata, prepdata_mean


def plot_trendnoise(typeplot = 'Perturbative Noise'):
    noises = [0, 0.1, 0.2, 0.3, 0.4]
    outliers = [0, 0.2, 0.4, 0.6]
    pathjsnon = '../resultsRansacExp.json'
    pathjsnon_gc = '../../resultsRansacGCExp_tot.json'
    prepdata, prepdata_mean = line_plots_extrcdata(pathjsnon, noises, outliers, typeplot)
    prepdata_gc, prepdata_gc_mean = line_plots_extrcdata(pathjsnon_gc, noises, outliers, typeplot)
    #print(dic_plot_cf)
    #print(dic_plot_cf['0.4'])
    print(prepdata_mean)
    plt.violinplot(prepdata)
    ovio = plt.violinplot(prepdata_gc)#, tick_labels=noises)
    for ov in ovio['bodies']:
        ov.set_facecolor('orange')
    if typeplot == 'Perturbative Noise':
        plt.xticks(np.arange(1, len(noises)+1, 1), labels=noises)
    
    elif typeplot == 'Outlier injection':
        plt.xticks(np.arange(1, len(outliers)+1, 1), labels=outliers)
    locs=plt.xticks()[0]
    plt.plot(locs, prepdata_mean, label="Ransac")
    plt.plot(locs, prepdata_gc_mean, label="Ransac + GC")
    plt.legend()
    
    plt.xlabel(typeplot)
    plt.ylabel("Chamfer Distance")
    plt.show()

        


def single_model(n_pc, algo = 'Van'):
    d_algo = {'Van' : ransac_vanilla, 'LO' : ransac_LO, 'GC': ransacGCsimpy}

    #offline_aggr_json()
    #make_plots()
    #typeplot = 'Perturbative Noise' #'Perturbative Noise' # 'Outlier injection'
    #plot_trendnoise(typeplot)
    #sys.exit()
    dic_experiments = {}
    noisy_run = False
    if noisy_run:
        noisy =    [0.1, 0.2, 0.3, 0.4] #[0,0.1]  #[0.2, 0.3, 0.4]
        outliers = [0] # [0, 0.2, 0.4, 0.6] #[0,0.2]  #[0.4, 0.6]
    else:
        noisy =    [0.2] #[0.1, 0.2, 0.3, 0.4] #[0,0.1]  #[0.2, 0.3, 0.4]
        outliers = [0.1]#, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4] # [0, 0.2, 0.4, 0.6] #[0,0.2]  #[0.4, 0.6]
    consensus_function = computeConsensus
    ransacAlgo = d_algo[algo]
    signal = f'{algo}_'
    flag_print = f'fs{algo}'
    minRun = False
    ripetitions = 20
    num_iteration = 500
    input_pointcloud = [f'supersingle{i}_{ep}_{lv}' for i, ep, lv in product(n_pc, noisy, outliers)]
    tempn = '-'.join(map(str,  noisy))
    
    templv = '-'.join(map(str,  outliers))
    tempc = '-'.join(map(str, n_pc))
    # '-'.join(nois) + '-'.join(nois)
    res_ref = '_'.join( [tempc , tempn , templv])
    print('exp on ', res_ref, 'algo:', ransacAlgo.__name__)
    print('with consensus: ', consensus_function.__name__, 'with minimization set to:', minRun)
    print(signal)
    print(flag_print)
    #plot_result(input_pointcloud)
    #sys.exit()
    #pbar =  tqdm(input_pointcloud, leave=True, desc='Ransac experiment on diff pc')
    for inp in input_pointcloud:
        spli = inp.split('_')
        sigma_noise = float(spli[-2]) #np.sqrt(float(spli[-2]))
        if sigma_noise == 0.0:
            threshold = 0.1
        else:
            threshold = 3 * sigma_noise
        dic_experiments[inp] = []
        pbar =  tqdm(range(ripetitions), leave=True, desc=f'Ransac experiment on {inp}')
        for ripe in pbar: 
            pointcloud = read_PointCloud(inp)
            normals_pointcloud = read_PointCloud(f'normals_{inp}')
            graph, norCoh = graph_estimation(pointcloud, normals_pointcloud)
            #print('graph', graph)
            #print('norCoh', norCoh)
            #sys.exit()
            best_mod, dictiorary_singlerun = ransacAlgo(pointcloud, threshold, (inp, ripe), num_iteration, graph=[graph, norCoh], 
                                                        cons_func=consensus_function, isMin=minRun, inner=None)
            #original = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pointcloud.astype("float64"))).paint_uniform_color([0,0,0])
            #x, y, z = create_superquadric_from_param(best_mod, 1000, 0.1)
            #mod = np.array([x, y, z]).T
            #vismod = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(mod.astype("float64"))).paint_uniform_color([0,0,1])
            #o3d.visualization.draw([original, vismod])
            dic_experiments[inp].append(dictiorary_singlerun)
    
    #print(json.dumps(dic_experiments, indent=2))
    
    
    patsave = f'{flag_print}resultsRansac{signal}Exp{res_ref}.json'
    with open(patsave, 'w') as fp:
        json.dump(dic_experiments, fp, indent = 2)

''''
    Need to aggregate the single ransac dic into the 
'''
def aggregateSingleRan(singlerundict):
    finaldict = {}
    for i, singlerun in enumerate(singlerundict):
        ref = singlerun['bestconsensus_strike'][-1]
        ref['optTime'] = singlerun['ranTime']
        ref['countOPT'] = singlerun['countOPT']
        finaldict[f'model{i}'] = ref
    return finaldict


'''
    Validate solution and update pintcloud.
'''
def update_pointcloud(pointcloud, normals, best_model, thres):
    # validate solution
    # compute inliers of model from thres
    residuals = np.sqrt(radialDist_torch(best_model, pointcloud).numpy())
    idxinl = np.where(residuals <= thres)[0]

    inliers = pointcloud[idxinl]
    numinliers = len(idxinl)
    # update pointcloud
    if numinliers < 20: # no modello bello
        return pointcloud, normals, False
    else:
        newPC = np.delete(pointcloud, idxinl, axis=0)
        newNOR = np.delete(normals, idxinl, axis=0)
        return newPC, newNOR, True


def seq_ransac(pointcloud, normals_pointcloud, max_models, threshold, infopc, ransacAlgo, consensus_function, minRun, num_iteration):
   
     
    
    runDictList = []
    best_models = []
    caridnality_input = len(pointcloud)
    pbar = tqdm(range(max_models), leave=True, desc=f'Seq.Ransac experiment')

    for k in pbar: #range(max_models):    
        graph, norCoh = graph_estimation(pointcloud, normals_pointcloud)
        (inp, ripe) = infopc 
        best_mod, dictiorary_singlerun = ransacAlgo(pointcloud, threshold, (inp, ripe), num_iteration, graph=[graph, norCoh], 
                                                        cons_func=consensus_function, isMin=minRun, inner=None)
        pointcloud, normals_pointcloud, val_sol = update_pointcloud(pointcloud, normals_pointcloud, best_mod, threshold)
        if val_sol:
            runDictList.append(dictiorary_singlerun)
            best_models.append(best_mod.tolist())
        if len(pointcloud) < 0.1 * caridnality_input:
            break
    runDictList = aggregateSingleRan(runDictList)
    return runDictList, best_models

def multiple_model(n_pc, algo = 'Van'):
    d_algo = {'Van' : ransac_vanilla, 'LO' : ransac_LO, 'GC': ransacGCsimpy}
    print(n_pc)
    dic_experiments = {}
    nam = n_pc[0]
    n_pc = [nam]
    signal = 'Realplotting'
    flag = algo
    if 'Real' not in signal:
        lout = n_pc[1]
        nois = [0.1]  #, 0.1, 0.2]
        lovt = [lout] # [0.1]#, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]  #.4, 0.2]
    ripetitions = 1
    
    if 'Real' in signal:
        res_ref = nam
    else:
        tempn = '-'.join(map(str,  nois))
        templv = '-'.join(map(str,  lovt))
        tempc = '-'.join(map(str, n_pc))
        # '-'.join(nois) + '-'.join(nois)
        res_ref = '_'.join( [tempc , tempn , templv])

    print(res_ref)
    print('exp on ', res_ref)
    print(signal)
    print(flag)
    ransacAlgo = d_algo[algo]
    consensus_function = computeConsensus
    minRun = False
    num_ite = 1
    print('algo:', ransacAlgo.__name__)
    print('with consensus: ', consensus_function.__name__, 'with minimization set to:', minRun)
    #sys.exit()

    if 'Real' in signal:
        input_pointcloud = [f'{np}' for np in n_pc]
    else:
        input_pointcloud = [f'{np}_{no}_{lo}' for np, no, lo in product(n_pc, nois, lovt)]
    print(input_pointcloud)

    

    for pc in input_pointcloud:
        spli = pc.split('_')
        sigma_noise = 0.0# float(spli[-2]) #np.sqrt(float(spli[-2]))
        if sigma_noise == 0.0:
            threshold = 0.01
            # verylow = 0.01, low = 0.05, mid = 0.08
        else:
            threshold = 3 * sigma_noise
        dic_experiments[pc] = []
        #pbar = tqdm(range(ripetitions), leave=True, desc=f'Seq.Ransac experiment on {pc}')
        for ripe in range(ripetitions):
            seqransac_glob_time_start = time.time()
            pointcloud = read_PointCloud(pc)
            normalspointcloud = read_PointCloud(f'normals_{pc}')
            datapar = f'data/synt_multimodel_valid/models_parameter_{pc}.pickle'
            try:
                with open(datapar, 'rb') as handle:
                    gt_param = pickle.load(handle)
                    num_models = len(gt_param)
            except:
                num_models = 20
            print(f'searching for {num_models} models:')
            rundict, bestmodles = seq_ransac(copy.deepcopy(pointcloud), copy.deepcopy(normalspointcloud), num_models, threshold, (pc, ripe),
                                             ransacAlgo=ransacAlgo, consensus_function=consensus_function, minRun=minRun, num_iteration=num_ite)
            
            rundict['globtime'] = time.time() - seqransac_glob_time_start
            rundict['bestmodels'] = bestmodles
            dic_experiments[pc].append(rundict)
    
    
    patsave = f'multimodels/resultsReal_{flag}_Exp_{res_ref}_{signal}.json'
    with open(patsave, 'w') as fp:
        json.dump(dic_experiments, fp, indent = 2)





if __name__ == "__main__":

    '''path = "data/synt_multimodel_valid/"


    entries = [f for f in os.listdir(path) if f.endswith('.ply')]

    with open("pathdict.json", "r") as handle:
        dict_input = json.load(handle)
    
    for en in entries:
        dict_input.update({en.removesuffix(".ply"):f'{path}{en}'})
        #dict_input[en] = f'{path}{en.removesuffix(".ply")}'

    with open("pathdict.json", "w") as handle:
        json.dump(dict_input, fp=handle, indent=4)
    sys.exit(0)'''



    if len(sys.argv) > 1:
        n_pc = []
        type_model = sys.argv[1]
        alog = sys.argv[2]
        for av in sys.argv[3:]:
            n_pc.append(av)
    
    if type_model == 'single':
        single_model(n_pc, alog)
    elif type_model == 'multiple':
        multiple_model(n_pc, alog)