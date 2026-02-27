# TODO: rifare sampling patch. [????]
import copy
import numpy as np
from numpy.lib.stride_tricks import as_strided

"""
file.py of utilities functions shared along the steps
"""


"""
Deprecated.
"""
def computeConstraint():

    #return np.array([[1, 0 , 0, 0, 0, 0, 0, 0, 0]])

    return ({'name': 0, 'fun': lambda x: x[0] - 0.5},
            {'name': 1, 'fun': lambda x: x[1] - 0.5},
            {'name': 2, 'fun': lambda x: x[2] - 0.5},
            {'name': 3, 'fun': lambda x: x[3] - 0.01},
            {'name': 4, 'fun': lambda x: -x[3] + 1.99},
            {'name': 5, 'fun': lambda x: x[4] - 0.01},
            {'name': 6, 'fun': lambda x: -x[4] + 1.99},
            {'name': 7, 'fun': lambda x: x[5] - 0.01},
            {'name': 8, 'fun': lambda x: -x[5] + 2 * np.pi},
            {'name': 9, 'fun': lambda x: x[6] - 0.01},
            {'name': 10, 'fun': lambda x: -x[6] + 2 * np.pi},
            {'name': 11, 'fun': lambda x: x[7] - 0.01},
            {'name': 12, 'fun': lambda x: -x[7] + 2 * np.pi},
            {'name': 13, 'fun': lambda x: -x[0] + 6},
            {'name': 14, 'fun': lambda x: -x[1] + 6},
            {'name': 15, 'fun': lambda x: -x[2] + 6},

            )


"""
Deprecated.
"""
def computeA(cons):

    At = np.zeros((len(cons), 11))
    At[0, 0] = 1
    At[1, 1] = 1
    At[2, 2] = 1
    At[3, 3] = 1
    At[4, 3] = -1
    At[5, 4] = 1
    At[6, 4] = -1
    At[7, 5] = 1
    At[8, 5] = -1
    At[9, 6] = 1
    At[10, 6] = -1
    At[11, 7] = 1
    At[12, 7] = -1
    At[13, 0] = -1
    At[14, 1] = -1
    At[15, 2] = -1

    return  At.T

"""
Build the covariance matrix of the points, aims to find the centre of the points.
"""
def matrix_cov_mat(vet):

    M = np.array([[vet[1]**2 + vet[2]**2, -vet[1]*vet[0], -vet[2]*vet[0]],
                  [-vet[0]*vet[1], vet[0]**2 + vet[2]**2, -vet[2]*vet[1]],
                  [-vet[0]*vet[2], -vet[1]*vet[2], vet[0]**2 + vet[1]**2]])
    return M

"""
Build the covariance matrix of the points, aims to find the centre of the points.
"""
def compute_cov_mat(poincloud):
    mean = np.mean(poincloud, axis=0)


    sum = np.zeros((3,3))
    for i in range(poincloud.shape[0]):
        sum = sum + matrix_cov_mat(poincloud[i,:]-mean)
    return sum/poincloud.shape[0]


"""
Compute rotation matrix from the angles.
"""
def computerot(phi, theta, psi):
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
    par = r.ravel()
    nx, ox, ax, ny, oy, ay, nz, oz, az = par
    return nx, ox, ax, ny, oy, ay, nz, oz, az

"""
KNN witha labelled data.
"""
def k_nn_label(point, pc_lb):
        pc = pc_lb[:,:3]
        temp = as_strided(point, strides=(0, point.strides[0]), shape=pc.shape)
        dis = np.add(pc, - temp)
        vet = np.linalg.norm(dis, axis=1)
        idx_min = vet.argsort(axis=0)[0]
        return pc[idx_min], idx_min, pc_lb[idx_min, 3]


"""
Compute the minimal distance between a point and all the other points in the pointcloud.
"""
def min_dist(point, pointcloud, min = True):
    temp = as_strided(point, strides=(0, point.strides[0]), shape=pointcloud.shape)
    dis = np.add(pointcloud, - temp)
    if min:
        vet = np.linalg.norm(dis, axis=1, ord=2)
        return np.min(vet)
    else:
        vet = np.linalg.norm(dis, axis=1, ord=2)
        return vet


"""
Evaluate implicit function of superquadric.
"""
def f_evaluation(data_row, parameters):
    T = computeT(computerot(parameters[5], parameters[6], parameters[7]), parameters[8], parameters[9], parameters[10])
    Tinv = np.linalg.inv(T)
    data = np.concatenate((data_row, np.ones(1)), axis=0)
    data_canon = Tinv @ data

    x, y, z, uno = data_canon # need to center point as the sq
      
    a1, a2, a3, ep1, ep2 = parameters[:5]

    return ((((x)**2 / a1**2) ** (1 / ep2) + ((y)**2 / a2**2) ** (1 / ep2)) ** (ep2 / ep1) + ((z)**2 / a3**2) ** (1 / ep1))



"""
Compute transformation matrix from the rotation matrix and translaction vector.
"""
def computeT(R, px, py, pz):
    t = np.array([px, py, pz, 1])
    R = np.array(R).reshape((3, 3))
    R = np.vstack((R, np.zeros((3))))
    T = np.vstack((R.T, t.T)).T
    return T


"""
To sample points on superquadric model for visualization purpouse.
"""
def dtheta(prev, arclen, ts, theta):
    a1, a2, ep = theta
    if prev < ts:
        dt = np.abs(np.power(arclen / a2 + np.power(prev, ep), (1/ep)) - prev)
    else:
        dt = arclen/ep * np.sqrt((np.cos(prev)**2 * np.sin(prev)**2)/(a1**2 * np.cos(prev)**(2*ep)*np.sin(prev)**4 +
                                                                      a2**2 * np.sin(prev)**(2*ep)*np.cos(prev)**4))
    return dt

"""
To sample points on superquadric model for visualization purpouse.
"""
def superelipse(th, theta):
    a1, a2, ep = theta
    points = np.zeros((2, th.shape[0]))
    points[0] = a1 * np.sign(np.cos(th)) * np.abs(np.cos(th)) ** ep
    points[1] = a2 * np.sign(np.sin(th)) * np.abs(np.sin(th)) ** ep
    return points



"""
To sample points on superquadric model for visualization purpouse.
"""
def sampleSuperelipse(theta, ts = 1e-10, nlim = 10000, arclenght = 0.1):


    th = np.zeros(nlim)
    th[0] = 0
    for i in range(nlim):
        dt = dtheta(th[i], arclenght, ts, theta)
        th_temp = th[i] + dt
        if th_temp > np.pi / 2:
            break
        else:
            if i + 1 < nlim:
                th[i + 1] = th_temp
            else:
                raise Exception(
                'Number of the sampled points exceed the preset limit', nlim,
                'Please decrease the sampling arclength.'
                )
    crit = i +1
    a1, a2, ep = theta
    theta_flip = np.array([a2, a1, ep])
    for j in range(crit + 1, nlim):
        dt = dtheta(th[j], arclenght, ts, theta_flip)
        th_temp = th[j] + dt
        if th_temp > np.pi / 2:
            break
        else:
            if j + 1 < nlim:
                th[j + 1] = th_temp
            else:
                raise Exception(
                'Number of the sampled points exceed the preset limit', nlim,
                'Please decrease the sampling arclength.'
                )
    th = th[0: j + 1]

    point_fw = superelipse(th[0:crit+1], theta)
    point_bw = np.flip(superelipse(th[crit+1:j+1], theta_flip), (0,1))
    point = np.concatenate((point_fw, point_bw), 1)
    point = np.concatenate((point, np.flip(point[:, 0: j], 1) * np.array([[-1], [1]]),
                            point[:, 1: j + 1] * np.array([[-1], [-1]]),
                            np.flip(point[:, 0: j], 1) * np.array([[1], [-1]])), 1)
    return point

"""
Generate the points on the surface of a superquadric described by its parameters.
"""
def create_superquadric_from_param(boldTheta, n=72, ac = 0.1):
    a1, a2, a3, ep1, ep2, phi, theta, psi, px, py, pz = boldTheta
    # eta, tra -pi/2 a pi/2
    s_eta = sampleSuperelipse(np.array([1, a3, ep1]), nlim=n, arclenght=ac) #np.linspace(-np.pi / 2.0, np.pi / 2.0, num=n)
    # theta, tra -pi e pi
    s_omega = sampleSuperelipse(np.array([a1, a2, ep2]), nlim=n, arclenght=ac)#np.linspace(-np.pi, np.pi, num=n)
    # preallocate meshgrid
    x_mesh = np.ones((np.shape(s_omega)[1], np.shape(s_eta)[1]))
    y_mesh = np.ones((np.shape(s_omega)[1], np.shape(s_eta)[1]))
    z_mesh = np.ones((np.shape(s_omega)[1], np.shape(s_eta)[1]))
    T = computeT(computerot(phi, theta, psi), px, py, pz)
    for m in range(np.shape(s_omega)[1]):
        for n in range(np.shape(s_eta)[1]):
            point_temp = np.zeros(4)
            point_temp[0: 2] = s_omega[:, m] * s_eta[0, n]
            point_temp[2] = s_eta[1, n]
            point_temp[3] = 1
            point_temp = T @ point_temp


            x_mesh[m, n] = point_temp[0]
            y_mesh[m, n] = point_temp[1]
            z_mesh[m, n] = point_temp[2]


    return x_mesh.ravel(), y_mesh.ravel(), z_mesh.ravel()



"""
Compue the scale of a given axis.
"""
def computeScale(x):
    x_max = np.max(x)
    x_min = np.min(x)
    return np.abs(x_max - x_min) #/ 2  # il fratto 2 l'ho aggiunto io



""""
Initialize the parameters for the LM optimization.
"""
def initilize_params(x, y, z):
    # exp params to 1, elipsoid
    ep1 = 1  # boldTheta[3]
    ep2 = 1  # boldTheta[4]
    # center of gravity for translation
    px = np.mean(x)  # boldTheta[8]
    py = np.mean(y)  # boldTheta[9]
    pz = np.mean(z)  # boldTheta[10]
    # compute matrix of moments M to find proper rotation
    #M = computeMoments(x, y, z)
    M = compute_cov_mat(np.array([x, y, z]).T)
    try:
        eigenvalues, Rot = np.linalg.eig(M)
        #print(eigenvalues)  
        sortidx = np.argsort(eigenvalues)
        #print(Rot)
        #eigenvalues = eigenvalues[sortidx]
        #print(eigenvalues)
        #Rot = Rot[:,sortidx]
        #print(Rot)
        axis_label = [0, 1, 2] # 0: x, 1: y, 2: z
        #print(axis_label)
        if np.abs(eigenvalues[0] - eigenvalues[1]) >= np.abs(eigenvalues[1] - eigenvalues[2]):
            t_a_l = axis_label[-1]
            axis_label[-1] = axis_label[0]
            axis_label[0] = t_a_l
            Rot = Rot[:,axis_label]
        #print(axis_label)
        


        #print(Rot @ Rot.T)
        
    except:
        print('init error')
        Rot = np.eye(3)
    # rot parameters
    epsilon = 1e-8

    if Rot[2,0] != 1 or Rot[2,0] != -1:
        theta_1 = - np.arcsin(Rot[2, 0])  # boldTheta[6]
        theta_2 = np.pi - theta_1
        costheta = np.cos(theta_1)
        if np.abs(costheta) < epsilon:
            psi_1 = phi_1 = 0.0
        else:
            psi_1 = np.arctan2(Rot[1, 0] / costheta, Rot[0, 0] / costheta)  

            phi_1 = np.arctan2(Rot[2, 1] / costheta, Rot[2, 2] / costheta) 
        #psi_2 = np.arctan2(Rot[1, 0] / np.cos(theta_2), Rot[0, 0] / np.cos(theta_2))  
        #phi_2 = np.arctan2(Rot[2, 1] / np.cos(theta_2), Rot[2, 2] / np.cos(theta_2)) 
        phi = phi_1
        theta = theta_1
        psi = psi_1
    else:
        psi = 0
        if Rot[2,0] == -1:
            theta = np.pi/2
            phi = psi + np.arctan2(Rot[0,1], Rot[0,2])
        else:
            theta = -np.pi/2
            phi = -psi + np.arctan2(-Rot[0,1], -Rot[0,2])
    # estimate size

    a1 = computeScale(x)  # boldTheta[0]
    a2 = computeScale(y)  # boldTheta[1]
    a3 = computeScale(z)  # boldTheta[2]

    boldTheta = np.array([a1, a2, a3, ep1, ep2, phi, theta, psi, px, py, pz])
    #boldTheta_2 = np.array([a1, a2, a3, ep1, ep2, phi_2, theta_2, psi_2, px, py, pz])
    return boldTheta, axis_label

"""
Construction of the graph from the pointcloud and computation of the normal's coherency between neighbours.
Parameters:
normals (ndarray[n,3]): input normal of the points.
Returns:
(graph_dict, normal_return) (tupla): a dictionary with the graph information (neigh for each point)
                and normal_return, another dictionary with the normal coherency information store 
                follow thw graph dictionary order.
"""
def graph_estimation(pointcloud, normals):
    # definiamo il neighboor come tutti i punti nella sfera 0.5 centrata nel punto
    # per ogni punto distanza dagli altri
    if normals is None:
        normal_return = None
    else:
        normal_return = dict.fromkeys(range(normals.shape[0]))
    #print('compute graph')
    graph = None
    gap = 5
    graph_dict = dict.fromkeys(range(pointcloud.shape[0]))
    #print(graph_dict)
    min_best = []
    vets = []
    for i in range(pointcloud.shape[0]):
        p = pointcloud[i]
        vet = min_dist(p, pointcloud, min=False)
        v = vet[vet > 0.0]
        min = np.min(v)
        min_best.append(min)
        vets.append(vet)
    
    i = 0
    min_best = np.max(min_best) * 0.75
    #print('min best', min_best)
    for vet in vets:
        idx_tot = np.where(vet <= min_best)[0]
        #if idx_tot.shape[0] == 1:
        #    continue
        idx = idx_tot[np.argsort(vet[idx_tot])]
        if idx.shape[0] > gap + 1:
            idx = idx[1:gap+1]
        else:
            idx = idx[1:]
        graph_dict[i] = idx.tolist()
        residual = vet[idx]
        tmp = [(i, id) for id in idx]
        
        nor_co = [normalscoherency(normals[i], normals[j])  for j in idx]
        normal_return[i] = nor_co 
        #print(tmp)
        if graph is None:
            graph = tmp
        else:
            graph = graph + tmp
        i += 1
    #print(normal_return)
    #print(graph_dict)
    #line_set = o3d.geometry.LineSet(points = o3d.utility.Vector3dVector(self.pointcloud.astype('float64')),
    #                                lines = o3d.utility.Vector2iVector(graph))
    #line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0]])
    #pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self.pointcloud.astype('float64')))
    #o3d.visualization.draw([pcd, line_set])
   
    return (graph_dict, normal_return)

"""
    Computation of the coherency between adjacent points' normals vector.

    Parameters:
    ni (ndarray[3]): normal vector of the first point.
    nj (ndarray[3]): normal vector of the second point.

    Returns:
    dotn (float): coherency term between the two vector = 1/2 * [(ni (*) nj) + 1]
    """
def normalscoherency(ni, nj):
    # to ensure correctness we normalize the normals
    ni = ni/np.linalg.norm(ni)
    nj = nj/np.linalg.norm(nj)
    # in case of vectors with norm equal 1, dot product is equal to the cos of the angle between the vectors themself 
    dotn = 0.5 * (1 + ni.dot(nj))
    if dotn <= 0: # cos theta <= 0 menas that theta is equal or bigger than pi/2
        return 0
    else:
        return dotn