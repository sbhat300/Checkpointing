import taichi as ti
import os

real = ti.f64
ti.init(arch=ti.cpu, random_seed=0, default_fp=real) 

window = ti.ui.Window("Taichi Cloth Simulation on GGUI", (1024, 1024),
                      vsync=True)
canvas = window.get_canvas()
canvas.set_background_color((1, 1, 1))
scene = window.get_scene()
camera = ti.ui.Camera()

scalar = lambda: ti.field(dtype=real)
vec = lambda: ti.Vector.field(3, dtype=real)

n = 128
quad_size = 1.0 / n
dt = 4e-2 / n
ITERATIONS = 500
CHECKPOINTS = 50
assert ITERATIONS % CHECKPOINTS == 0, 'SUBDIVISIONS SHOULD NOT BE A DECIMAL'
SUB_ITERATIONS = int(ITERATIONS / CHECKPOINTS)
LEARNING_ITERATIONS = 100
LEARNING_RATE = 1e-6

gravity = ti.Vector([0, -9.8, 0])
spring_Y = 3e4
dashpot_damping = 1e4
drag_damping = 1

ball_radius = 0.3
ball_center = vec()
x = vec()
v = vec()
outputs = vec()
initial_v = vec()
loss = scalar()

checkpoints = {
    'x': vec(),
    'v': vec()
}

num_triangles = (n - 1) * (n - 1) * 2
indices = ti.field(int, shape=num_triangles * 3)
vertices = ti.Vector.field(3, dtype=float, shape=n * n)
colors = ti.Vector.field(3, dtype=float, shape=n * n)

spring_offsets = []
for i in range(-2, 3):
    for j in range(-2, 3):
        if (i, j) != (0, 0) and abs(i) + abs(j) <= 2:
            spring_offsets.append(ti.Vector([i, j]))
            
def allocate_fields():
    ti.root.dense(ti.ijk, (SUB_ITERATIONS + 1, n, n)).place(x, v, x.grad, v.grad)
    ti.root.dense(ti.ij, (n, n)).place(outputs)
    ti.root.place(initial_v, initial_v.grad)
    ti.root.dense(ti.i, 1).place(ball_center, ball_center.grad)
    ti.root.place(loss, loss.grad)
    
    ti.root.dense(ti.ijk, (CHECKPOINTS + 1, n, n)).place(checkpoints['x'], checkpoints['v'], 
                                                         checkpoints['x'].grad, checkpoints['v'].grad)
    
    initial_v[None].xyz = 0.2, 0, 0.2
    loss[None] = 0
    
    # ti.root.lazy_grad()
    
def read_outputs():
    s = ''
    with open('/Users/shreyas/SIGGRAPH_2025/cloth_target.txt', 'r') as f:
        s = f.read()
    s = s.split(';')
    pos = 0
    for i in range(n):
        for j in range(n):
            indiv = s[pos].split(',')
            outputs[i, j] = [float(indiv[0]), float(indiv[1]), float(indiv[2])]
            pos += 1
            
@ti.kernel
def update_vertices(s: int):
    for i, j in ti.ndrange(n, n):
        vertices[i * n + j] = float(x[s, i, j])
            
@ti.kernel
def initialize_mass_points():

    for i, j in ti.ndrange(n, n):
        ball_center[0].xyz = 0, 0, 0
        checkpoints['x'][0, i, j] = [
            i * quad_size - 0.5 + -0.02, 0.6,
            j * quad_size - 0.5 + 0.03
        ]
        checkpoints['v'][0, i, j] = [initial_v[None][0], initial_v[None][1], initial_v[None][2]]


@ti.kernel
def initialize_mesh_indices():
    for i, j in ti.ndrange(n - 1, n - 1):
        quad_id = (i * (n - 1)) + j
        # 1st triangle of the square
        indices[quad_id * 6 + 0] = i * n + j
        indices[quad_id * 6 + 1] = (i + 1) * n + j
        indices[quad_id * 6 + 2] = i * n + (j + 1)
        # 2nd triangle of the square
        indices[quad_id * 6 + 3] = (i + 1) * n + j + 1
        indices[quad_id * 6 + 4] = i * n + (j + 1)
        indices[quad_id * 6 + 5] = (i + 1) * n + j

    for i, j in ti.ndrange(n, n):
        if (i // 4 + j // 4) % 2 == 0:
            colors[i * n + j] = (0.22, 0.72, 0.52)
        else:
            colors[i * n + j] = (1, 0.334, 0.52)

@ti.kernel
def vel_upd(s: int):
    for i, j in ti.ndrange(n, n):
        force = ti.Vector([0.0, 0.0, 0.0])
        for spring_offset in ti.static(spring_offsets):
            k = i + spring_offset[0]
            l = j + spring_offset[1]
            if 0 <= k < n and 0 <= l < n:
                x_ij = x[s - 1, i, j] - x[s - 1, k, l]
                v_ij = (v[s - 1, i, j] + gravity * dt) - (v[s - 1, k, l] + gravity * dt)
                d = x_ij.normalized()
                #length
                current_dist = x_ij.norm()
                d1 = i - k
                d2 = j - l
                original_dist = quad_size * ti.math.sqrt(d1 * d1 + d2 * d2)
                # Spring force
                force += -spring_Y * d * (current_dist / original_dist - 1)
                # Dashpot damping
                force += -v_ij.dot(d) * d * dashpot_damping * quad_size

        vel = (v[s - 1, i, j] + force * dt + gravity * dt) * ti.exp(-drag_damping * dt)
        offset_to_center = x[s - 1, i, j] - ball_center[0]
        if offset_to_center.norm() <= ball_radius:
            # Velocity projection
            normal = offset_to_center.normalized(1e-5)
            vel -= ti.min(vel.dot(normal), 0) * normal
        v[s, i, j] += vel

@ti.kernel
def pos_upd(s: int):
    for i, j in ti.ndrange(n, n):
        x[s, i, j] += x[s - 1, i, j] + dt * v[s, i, j]
        
@ti.kernel
def reset_sim():
    for s, i, j in ti.ndrange(SUB_ITERATIONS + 1, n, n):
        x[s, i, j] = 0
        v[s, i, j] = 0

@ti.kernel
def reset_grads():
    for s, i, j in ti.ndrange(SUB_ITERATIONS + 1, n, n):
        x.grad[s, i, j] = 0
        v.grad[s, i, j] = 0

@ti.kernel
def reset():
    for s, i, j in ti.ndrange(SUB_ITERATIONS + 1, n, n):
        x[s, i, j] = 0
        x.grad[s, i, j] = 0
        v[s, i, j] = 0
        v.grad[s, i, j] = 0
        
    for c, i, j in ti.ndrange(CHECKPOINTS + 1, n, n):
        checkpoints['x'][c, i, j] = 0
        checkpoints['x'].grad[c, i, j] = 0
        checkpoints['v'][c, i, j] = 0
        checkpoints['v'].grad[c, i, j] = 0
        
    loss[None] = 0
    loss.grad[None] = 0
    ball_center.grad[0] = 0
    initial_v.grad[None] = 0

@ti.kernel
def load_state(s: int):
    for i, j in ti.ndrange(n, n):
        x[0, i, j] = checkpoints['x'][s, i, j]
        v[0, i, j] = checkpoints['v'][s, i, j]
        
@ti.kernel
def save_state(s: int):
    for i, j in ti.ndrange(n, n):
        checkpoints['x'][s, i, j] = x[SUB_ITERATIONS, i, j]
        checkpoints['v'][s, i, j] = v[SUB_ITERATIONS, i, j]
        
@ti.kernel
def load_grad(s: int):
    for i, j in ti.ndrange(n, n):
        x.grad[SUB_ITERATIONS, i, j] = checkpoints['x'].grad[s, i, j]
        v.grad[SUB_ITERATIONS, i, j] = checkpoints['v'].grad[s, i, j]
        
@ti.kernel
def save_grad(s: int):
    for i, j in ti.ndrange(n, n):
        checkpoints['x'].grad[s, i, j] = x.grad[0, i, j]
        checkpoints['v'].grad[s, i, j] = v.grad[0, i, j]
        
@ti.kernel
def save_last_grads():
    for i, j in ti.ndrange(n, n):
        checkpoints["x"].grad[CHECKPOINTS, i, j] = x.grad[SUB_ITERATIONS, i, j]
        checkpoints["v"].grad[CHECKPOINTS, i, j] = v.grad[SUB_ITERATIONS, i, j]
        
@ti.ad.grad_replaced
def substep(s: int):
    reset_sim()
    load_state(s)
    
    for times in range(1, SUB_ITERATIONS + 1):
        vel_upd(times)
        pos_upd(times)
        
    save_state(s + 1)
    
@ti.ad.grad_for(substep)
def substep_grad(s: int):
    reset_sim()
    load_state(s)
    
    for times in range(1, SUB_ITERATIONS + 1):
        vel_upd(times)
        pos_upd(times)
        
    load_grad(s + 1)
    
    for times in range(SUB_ITERATIONS, 0, -1):
        pos_upd.grad(times)
        vel_upd.grad(times)
                
    save_grad(s)
    reset_grads()

@ti.kernel
def calc_loss():
    for i, j in ti.ndrange(n, n):
        for k in range(3):
            diff = outputs[i, j][k] - x[SUB_ITERATIONS, i, j][k]
            loss[None] += (diff * diff) / (n * n * 3)
            
if __name__ == '__main__':
    OUTPUT = False
    
    allocate_fields()
    initialize_mesh_indices()
    if not OUTPUT:
        # reset()
        # initialize_mass_points()
        # for i in range(1, ITERATIONS + 1):
        #     vel_upd(i)
        #     pos_upd(i)
        #     if i % 50 == 0:
        #         update_vertices(i)

        #         camera.position(0.0, 0.0, 3)
        #         camera.lookat(0.0, 0.0, 0)
        #         scene.set_camera(camera)

        #         scene.point_light(pos=(0, 1, 2), color=(1, 1, 1))
        #         scene.ambient_light((0.5, 0.5, 0.5))
        #         scene.mesh(vertices,
        #                     indices=indices,
        #                     per_vertex_color=colors,
        #                     two_sided=True)

        #         # Draw a smaller ball to avoid visual penetration
        #         scene.particles(ball_center, radius=ball_radius * 0.9, color=(0.5, 0.42, 0.8))
        #         canvas.scene(scene)
        #         window.show()
        read_outputs()
        for l in range(LEARNING_ITERATIONS):
            reset()
            initialize_mass_points()
            for s in range(CHECKPOINTS):
                substep(s)
            with ti.ad.Tape(loss=loss):
                calc_loss()
            save_last_grads()
            for s in range(CHECKPOINTS - 1, -1, -1):
                substep.grad(s)
            initialize_mass_points.grad()

            initial_v[None][0] -= initial_v.grad[None][0] * LEARNING_RATE
            # initial_v[None][1] -= initial_v.grad[None][1] * scale
            initial_v[None][2] -= initial_v.grad[None][2] * LEARNING_RATE
            print(f'initial v: {initial_v[None][0]}, {initial_v[None][2]}')
            print(f'initial v grads: {initial_v.grad[None][0]},  {initial_v.grad[None][2]}')
            print(f'iter {l}, loss={loss[None]}')
    reset()
    initialize_mass_points()
    for i in range(1, ITERATIONS + 1):
        vel_upd(i)
        pos_upd(i)
        if i % 50 == 0:
            update_vertices(i)

            camera.position(0.0, 0.0, 3)
            camera.lookat(0.0, 0.0, 0)
            scene.set_camera(camera)

            scene.point_light(pos=(0, 1, 2), color=(1, 1, 1))
            scene.ambient_light((0.5, 0.5, 0.5))
            scene.mesh(vertices,
                        indices=indices,
                        per_vertex_color=colors,
                        two_sided=True)

            # Draw a smaller ball to avoid visual penetration
            scene.particles(ball_center, radius=ball_radius * 0.9, color=(0.5, 0.42, 0.8))
            canvas.scene(scene)
            window.show()
    
    if OUTPUT:
        with open('/Users/shreyas/SIGGRAPH_2025/cloth_target.txt', 'w') as f:
            acc = ''
            for i in range(n):
                for j in range(n):
                    acc += f'{str(x[ITERATIONS, i, j][0])},{str(x[ITERATIONS, i, j][1])},{str(x[ITERATIONS, i, j][2])};'
            f.write(acc)