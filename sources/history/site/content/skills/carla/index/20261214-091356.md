+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CARLA"
skill_id = "carla"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 5
description = "CARLA 自动驾驶仿真：服务端/客户端架构、地图与天气、传感器套件、Actor 与自动驾驶Agent、场景批量生成、传感器同步与数据录制，含代码与面试追问链。"
math = false
+++

# CARLA

> **等级**：进阶 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`carla`

## 技能概述

CARLA 是基于 Unreal Engine 的开源自动驾驶仿真器，提供逼真的城市/乡村场景、可配置的天气光照、丰富的传感器（相机/激光雷达/雷达/GNSS/IMU）以及可控的交通流与行人。它解决的核心问题是：**自动驾驶算法不可能只在真实道路training——成本高风险大、长尾场景难复现**。仿真让算法在安全环境中大规模、可重复、可标注地训练和评估。

主线：**架构（Server/Client）→ 世界与地图 → 传感器数据采集 → Actor 控制 → 场景/批生成 → 与真实数据闭环**。

```mermaid
flowchart TD
    A[CARLA Server<br/>Unreal Engine 渲染+物理] <-->|RPC 端口2000| B[Python Client]
    B --> C[World 世界<br/>地图/天气/时间]
    B --> D[Blueprint 库<br/>车辆/行人/传感器]
    D --> E[Sensor 传感器<br/>RGB/Depth/LiDAR/Radar/GNSS]
    E --> F[数据 + 真值<br/>image / pointcloud / bbox]
    B --> G[Actor 控制<br/>vehicle.apply_control]
    G --> H[Autopilot 或 自定义Agent]
    F --> I[感知/端到端训练]
    H --> J[闭环评估 route/collision]
```

## 架构与核心概念

CARLA 采用 **服务端-客户端**架构：Server 是 Unreal Engine 进程负责渲染与物理仿真，Client 通过 Python API（RPC，默认端口 2000）发送指令、读取传感器数据。核心对象：
- **World**：当前世界，管理地图、天气 (`set_weather`)、固定时间步；
- **BlueprintLibrary**：Actor 模板库，生成车辆、行人、传感器；
- **Actor**：世界中的实体（ vehicle/walker/sensor），可 `set_transform`、`apply_control`；
- **Sensor**：挂载到 vehicle 上，注册 `listen(callback)` 异步或 `get_data` 同步取数；
- **Spectator**：观察者相机。

**同步模式**很关键：默认异步（各组件自由跑），做数据采集时用同步模式（`world.tick()` 手动推进 + 传感器 `waiting_for_tick()`），保证多传感器严格时间对齐、帧一致——这对多传感器融合训练至关重要。

## 传感器与真值

CARLA 强大之处在于传感器输出自带**真值标注**：
- `sensor.camera.rgb` / `depth` / `semantic_segmentation`：图像、深度、语义分割；
- `sensor.lidar.ray_cast`：点云（可加 `ray_cast_semantic` 得到逐点语义）；
- `sensor.other.radar` / `gnss` / `imu`：雷达、定位、惯导；
- `sensor.other.collision` / `lane_invasion`：碰撞与压线事件（评估用）。

每帧传感器数据附带 `frame` 编号，且可拿到场景中所有 Actor 的 3D 包围盒（经 `world.get_actors()`），自动生成 2D/3D 检测标注，省去人工标注成本。

## 场景批量生成

大规模训练需要**批量、多样、可复现**的场景生成：
- 用 `carla.Config` 设置地图、天气、交通流密度、种子；
- 随机化生成点（spawn points）、Actor 的颜色/车型、天气组合（雨/雾/夜）、交通行为；
- `carla.Transform` 设定位姿，用随机种子保证可复现；
- 用 **ScenarioRunner** 定义交通场景（切车、行人横穿、前方急刹）做闭环评估；
- 批量导出为数据集（图像 + 点云 + 标注 + 车辆状态），供离线训练。

工程要点：渲染是最贵的一环，批量生成时用多进程、无渲染模式（`--no-rendering`）配合传感器输出，或降低分辨率；注意数据落盘 I/O 与存储成本。

## 代码：采集相机 + 真值

```python
import carla, queue

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()

# 开同步模式，保证多传感器帧对齐
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)

blueprints = world.get_blueprint_library()
ego = world.spawn_actor(blueprints.filter("vehicle.tesla.model3")[0],
                        world.get_map().get_spawn_points()[0])

cam_bp = blueprints.find("sensor.camera.rgb")
cam_bp.set_attribute("image_size_x", "640")
cam_bp.set_attribute("image_size_y", "360")
cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(1.5, 0, 2)),
                        attach_to=ego)

q = queue.Queue()
cam.listen(q.put)          # 异步回调：每帧把图像放进队列
world.tick()               # 推进一帧
image = q.get()            # image.frame / image.raw_data
print("frame:", image.frame)

cam.destroy(); ego.destroy()
```

## 面试追问链

- **Q：为什么自动驾驶需要仿真？** → 长尾/危险场景难在真实道路复现，仿真安全、可重复、可批量、自带真值。
- **Q：CARLA 同步模式为什么重要？** → 手动 tick 推进，多传感器严格帧对齐，避免异步导致的数据错位。
- **Q：CARLA 相比真实数据的优势与局限？** → 优势是标注免费、场景可控；局限是 sim2real gap（渲染/物理与真实有差异）。
- **Q：如何缩小 sim2real 差距？** → 域随机化（天气/光照/纹理扰动）、更真实渲染、真实数据微调、风格迁移。
- **Q：CARLA 怎么做闭环评估？** → 用 ScenarioRunner 定义路线与事件（碰撞/压线/闯红灯），统计成功率与违规次数。
- **Q：批量生成场景如何提效？** → 多进程、无渲染模式、随机种子可复现、并行落盘、控制分辨率。
- **Q：CARLA 传感器如何与训练管线衔接？** → 导出图像/点云+真值，转成 COCO/KITTI 等格式喂给感知/端到端模型（见 `cv-det`/`e2e-ad`）。
- **Q：CARLA 与真实采集如何配合？** → 仿真预训练 + 真实验证/微调，形成数据闭环，仿真覆盖长尾、真实保证分布一致。

<!-- course-full-migration:autodrive:Carla-Autoware联合仿真实战-f8ea67c5 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240301-Carla-Autoware联合仿真实战 · 第二章

Carla仿真器
简 易 版 Carla
安装与启动
系统要求:
Ubuntu 16.04/18.04.  Ubuntu 20.04也可以Build Carla, 但不支持Autoware,所以
不建议使用该版本。
Nvidia Drvier 提前安装好,并且电脑配置一个至少4G的GPU.
硬盘里至少预存100G空间
下载方式:
CARLA_0.9.10.1.tar.gz是本体;AdditionalMaps是附加地图
解压
https://github.com/carla-simulator/carla/releases
tar -xzvf CARLA_0.9.10.1.tar.gz

解压后如图所示
运行
如果遇到Segfault Signal 6 Caught(如下图) 不要慌,输入这个指令:
./CarlaUE4.sh

如果性能比较差:
视角按键说明
案例运行
首先通过Anaconda创建一个虚拟环境,在此环境下运行Carla
其他环境的安装
./CarlaUE4.sh -prefernvidia
./CarlaUE4.sh -quality-level=Low
#相关的启动配置
carla-rpc-port=N:侦听端口 N 处的客户端连接。默认情况下,流式端口 Streaming
port 设置为 N+1;
carla-streaming-port=N:指定用于传感器数据流的端口。 使用 0 获取随机未使用的
端口。 第二个端口将自动设置为 N + 1;
quality-level={Low,Epic}:更改图形质量级别;
-carla-server:让 carla以服务的方式运行;
-benchmark -fps=15:引擎以1/15秒的固定时间逐步运行;
-windowed -ResX=800 -ResY=600:屏幕窗口大小;
Q: 向下
E: 向上
W: 向视角前方
S: 向视角后方
A: 向视角左方
D: 向视角右方
conda create -n carla37 python=3.7(可选)
conda activate carla37(可选)
cd ~/carla/PythonAPI/examples
python -m pip install -r requirements.txt (可以创建虚拟环境,也可以
python2.7,pygame要安装1.9.6版本)
sudo apt-get install libomp5
sudo apt-get install libpng16-16
sudo apt-get install aria2

Python环境的导入,为了能够import carla成功,在bashrc中添加,前提是只用Python2或者
Python3
完成后,可以在终端输入python, import carla验证
这种方法可以保证在终端导入成功,如果使用类似Pycharm等IDE如果还是不成功,或者想
使用两个python,可以采用以下方法:
export
PYTHONPATH=$PYTHONPATH:~/CARLA_0.9.9/PythonAPI/carla/dist/carla-
0.9.9-py2.7-linux-x86_64.egg
export CARLA_ROOT=/home/wj/carla_0.9.10.1
cd ~/carla/PythonAPI/carla/dist
unzip carla-0.9.10-py2.7-linux-x86_64.egg -d carla-0.9.10-py2.7-
linux-x86_64
cd carla-0.9.10-py2.7-linux-x86_64,新建一个空白的setup.py,如图所示

在该空白py中写入
接着通过pip安装到python中,这里安装在python2中,python3同理
进入案例目录
1.手 动 控 制 汽 车
from distutils.core import setup
setup(name='carla',
version='0.9.10.1',
py_modules=['carla'],
)
pip2 install -e ~/.carla/PythonAPI/carla/dist/carla-0.9.10-py2.7-
linux-86_64
python manual_control.py
Q: 倒车
空格: 手刹
P: 开启/关闭自动驾驶
M: 切换到手动模式
,: 减档
.: 加档
CTRL + W : 同时按下 CTRL + W ,在放开 CTRL + W ,车会一直以 60 km/h 的速度
前进
L : 控制车灯切换。雾灯、近光灯等切换。

2.导 入 制 定 数 量 的 交 通 参 与 者 ( 车 、 行 人 、 摩 托 车 )
可以先执行这条语句再执行第一条,就能与50个进行交互
SHIFT + L : 切换远光灯
Z/X : 转向灯。Z 左转向,X 右转向。
I : 车内照明灯。
TAB : 切换视角
数字1-9或者N: 切换不同类型的 camera 和 lidar
G : 切换到毫米波雷达
V : 选地图图层 (Shift+V ,地图有多个图层,切换顺序和V 相反)
R : 时时记录车辆走行情况
CTRL + P : 回放R的记录
F1 : 显示/不显示页面左侧和sensor相关的一些信息,例如加速度,陀螺仪,GNSS等
H/? : H和?可以弹出帮助命令
ESC : 退出pygame
python spawn_npc.py -n 50

基础API调用
1. Client and World
首先是client,client 是用户同整个拟真环境进行信息交互的一个模块,用户对于拟真环境
的控制基本都要依托于它。Client的运行需要一个IP地址和一个端口来和server进行通信,
在一个server上同时可以有多个clent运行。
在启动Carla的时候可以设置端口
world是拟真环境。world包含了很多重要的方法比如说生成车辆行人等物品,改变天气,
获得环境中各种车辆的信息等。与可以多个同时运行的client不同,每次模拟中只会存在一
个world,并且在通过client更换地图时,这个world将被销毁并由新的代表新地图的world
代替。获得world之后,我们就可以通过它去访问其他在模拟中的物品,例如天气,观察
者,地图等
/CarlaUE4.sh -world-port=2023
client = carla.Client('localhost', 2023)#用户通过Client载体与python
API与仿真环境交互,所以我们第一步就是要创建Client,默认2000是端口,
client.set_timeout(2.0)#设置一个timeout时间防止连接时间过久,2.0是秒数。
client.load_world('Town01')#更改地图

天 气 设 置
属于carla.world的参数,所以我们可以通过调整参数来控制天气,调整有两种方式,一种是
手动设定每种天气属性的参数,另一种则是直接套用官方给出的预设,先看第一种:
另外一种使用预设的设置方法如下:
参 数 描 述
cloudiness (float)   云量,范围0-100,值为0时无云,值为100时天空完全被云覆
盖
precipitation (float)   降水量,范围0-100,值为0时没有降雨,值为100时为大雨
precipitation_deposits (float)   积水量,范围0-100,决定了道路上积水水洼的产
生,值为0时完全没有积水,为100时道路完全被水覆盖,注意水洼会在固定的地
点生成,没有随机性
wind_intensity (float)   风强,范围0-100,控制风的强度,从0-100为无风到强
风,风会影响雨和树叶的效果。
sun_azimuth_angle (float - degrees)   太阳方位角,范围0-360,单位为角度,值
为0时为UE引擎定义的天空球原点
sun_altitude_angle (float - degrees)   太阳高度角,范围-90-+90,单位为角
度,-90时代表午夜,+90时代表正午
fog_density (float)   雾气浓度,范围0-100,注意此属性只影响RGB相机的输出
fog_distance (float - meters)   雾气距离,范围0-inf,雾气到摄像机的距离
wetness (float)   湿度,范围0-100,可能会引起镜头水雾等,注意此属性只影响
RGB相机的输出
fog_falloff (float)   云雾密度,范围0-inf,该值越大云雾越浓同时云雾高度越低,
详情可参考 Fog Height Falloff
world = client.get_world()#构建的Client来获取仿真世界(World)
weather = carla.WeatherParameters(cloudiness=100.0,
precipitation=0.0,
fog_density=10.0)
world.set_weather(weather)
world.set_weather(carla.WeatherParameters.WetCloudySunset)

scattering_intensity (float)   散射强度,控制被散射而在雾中形成光柱的光的比
例,值为0时完全不散射
mie_scattering_scale (float)   米氏散射强度,控制米氏散射的强度(出现圆环型
光晕的概率),值为0时完全不散射
rayleigh_scattering_scale (float)   瑞利散射强度,控制瑞利散射强度,影响傍晚
天空红色等
dust_storm (float)   沙尘暴,范围0-100,控制沙尘暴天气的强度
2. Blueprint and Actor
Actor在Carla中是所有可以变化影响其他Actor并且对其他Actor作出反应的元素,包括:传
感器(sensor), 交通标志和信号灯(Traffic lights and signs), 车辆(Vehicle), 行人(Walker)。
Blueprints: Blueprints是创建生成Actor所需要的数据,包括模型,模型对应动画等。
构建好蓝图以后,下一步便是选定它的出生点。我们可以给固定的位子,也可以赋予随机的
位置,不过这个位置必须是空的位置。
汽车生成以后,我们便可以随意挪动它的初始位置,定义它的动态参数。
#如果想生成一个Actor, 必须要先定义它的蓝图(Blueprint),这就好比造东西前先要设
计图。
blueprint_library = world.get_blueprint_library()#拿到所有物体的蓝图
#可以对蓝图进行进一步的筛选
vehicle_blueprints =
world.get_blueprint_library().filter('*vehicle*')#获得车辆的蓝图
ped_blueprints =
world.get_blueprint_library().filter('*pedestrian*')#获得行人的蓝图
ego_vehicle_bp = vehicle_blueprints.find('vehicle.mercedes-
benz.coupe')#找到奔驰的蓝图
ego_vehicle_bp.set_attribute('color', '0, 0, 200')#给车加上特定的颜色
ego_vehicle_bp.set_attribute('role_name', 'hero')# 设置主车蓝图的属性中
的角色名
transform = random.choice(world.get_map().get_spawn_points())#找到所
有可以作为初始点的位置并随机选择一个
ego_vehicle = world.spawn_actor(ego_vehicle_bp, transform)#在这个位置
生成汽车

批量生成车辆
批量生成行人
location = ego_vehicle.get_location()
location.x += 10.0
ego_vehicle.set_location(location)
# 把它设置成自动驾驶模式
ego_vehicle.set_autopilot(True)
# actor.set_simulate_physics(False)#在中途将这辆车“冻住”,通过抹杀它的物理
仿真
#当这个脚本运行完后要将这个汽车销毁掉,否则它会一直存在于仿真世界,可能影响其他脚本
的运行。
ego_vehicle.destroy()# 如果注销单个Actor
client.apply_batch([carla.command.DestroyActor(x) for x in
actor_list])# 如果你有多个Actor 存在list里,想一起销毁。
# 创建车辆批量操作列表
number_of_vehicles = 50
batch = []
for i in range(min(number_of_vehicles, len(spawn_points))):
spawn_point = random.choice(spawn_points)  # 随机选择生成点
vehicle_bp = random.choice(vehicle_blueprints)  # 随机选择一辆车的
蓝图
batch.append(carla.command.SpawnActor(vehicle_bp, spawn_point))
spawn_points.remove(spawn_point)
# 执行批量操作
vehicles_id_list = []
for i, response in enumerate(client.apply_batch_sync(batch, True)):
if response.error:
logging.error(response.error)
else:
print("Spawned Actor", response.actor_id)
vehicles_id_list.append(response.actor_id)
# 设置车辆自动驾驶
vehicle = world.get_actor(response.actor_id)
vehicle.set_autopilot(True, traffic_manager.get_port())

车辆与行人一起行动的完整代码
#创建行人批量操作列表
number_of_pedestrian = 25
ped_spawn_points = []
controllers = []  # 用于存储所有的行人控制器
spawned_locs = set()  # 创建一个空集合来跟踪位置
for _ in range(number_of_pedestrian):
spawn_point = carla.Transform()
loc = world.get_random_location_from_navigation()
if loc != None and loc not in spawned_locs:#avoid adding
repeat ele
spawn_point.location = loc
spawned_locs.add(loc)
# 在地图上随机生成num_walkers个行人,每个行人为行人蓝图库中的随机
行人
walker_bp = random.choice(ped_blueprints)
if walker_bp.has_attribute('is_invincible'):#取消行人无敌
状态
walker_bp.set_attribute('is_invincible', 'false')
ped = world.try_spawn_actor(walker_bp, spawn_point)#生成
行人
ped_spawn_points.append(ped)
# 创建walker控制器
controller_bp = blueprint_library.find('controller.ai.walker')
# 为整批行人各自生成对应的控制器,并把控制器添加到代表批量控制器的列表中
for walker in world.get_actors().filter('*pedestrian*'):
controllers.append(world.try_spawn_actor(controller_bp,
carla.Transform(), walker))
# 批量启动行人控制器,并设置控制器参数
for i in range(len(controllers)):
destination = world.get_random_location_from_navigation()#
设置行人的行为,比如目的地和速度
speed = random.choice([1.5, 3.0])  # 走路或跑步的速度
if destination:
controllers[i].start()
controllers[i].go_to_location(destination)
controllers[i].set_max_speed(speed)
# 设置行人横穿马路的参数
world.set_pedestrians_cross_factor(10)

#coding=utf-8
import carla
import random
import time
import pygame
import numpy as np
import logging
def main():
client = carla.Client('localhost', 2000)#用户通过Client载体与
python API与仿真环境交互,所以我们第一部就是要创建Client
client.load_world('Town03')#选择加载的地图,03是默认的
client.set_timeout(5.0)#设置一个timeout时间防止连接时间过久
world = client.get_world()#构建的Client来获取仿真世界(World)
# 设置天气
weather = carla.WeatherParameters(cloudiness=100.0,
precipitation=0.0,
fog_density=10.0)
world.set_weather(weather)
# 获取蓝图库并设置ego_vehicle蓝图
ego_vehicle_bp =
world.get_blueprint_library().find('vehicle.mercedes-benz.coupe')#
找到奔驰的蓝图
ego_vehicle_bp.set_attribute('color', '0, 0, 200')#给车加上特定的
颜色
ego_vehicle_bp.set_attribute('role_name', 'my_car')# 设置主车蓝图
的属性中的角色名
# 获取生成点
spawn_points = world.get_map().get_spawn_points()
ego_spawn_point = random.choice(spawn_points)  # 随机选择一个初始
生成点
# 选择生成点并生成车辆
ego_vehicle = world.spawn_actor(ego_vehicle_bp,
ego_spawn_point)#在这个位置生成汽车
ego_vehicle.set_autopilot(True,8000)#autopliot
# 获取车辆蓝图
blueprint_library = world.get_blueprint_library()
vehicle_blueprints = blueprint_library.filter('vehicle.audi.*')

spawn_points.remove(ego_spawn_point)  # 从可用生成点列表中移除已用点
# 创建车辆批量操作列表
number_of_vehicles = 20
batch = []
for i in range(min(number_of_vehicles, len(spawn_points))):
spawn_point = random.choice(spawn_points)  # 随机选择生成点
vehicle_bp = random.choice(vehicle_blueprints)  # 随机选择一
辆车的蓝图
batch.append(carla.command.SpawnActor(vehicle_bp,
spawn_point))
spawn_points.remove(spawn_point)
# 执行批量操作
other_vehicle_list = []
vehicles_id_list = []
for i, response in enumerate(client.apply_batch_sync(batch,
True)):
if response.error:
logging.error(response.error)
else:
print("Spawned Vehicle", response.actor_id)
vehicles_id_list.append(response.actor_id)
# 设置车辆自动驾驶
vehicle = world.get_actor(response.actor_id)
other_vehicle_list.append(vehicle)
vehicle.set_autopilot(True)
# vehicle.set_autopilot(True,
traffic_manager.get_port())
#创建行人批量操作列表
number_of_walkers = 100
percentage_pedestrians_running = 0.35# 设置跑步的行人比例
percentage_pedestrians_crossing = 0.2## 设置横穿马路的行人比例
# 获得整个的blueprint库并从中筛选出行人
ped_blueprints = blueprint_library.filter('*pedestrian*')
ped_spawn_points = []#行人的地点
for i in range(number_of_walkers):
spawn_point = carla.Transform()
loc = world.get_random_location_from_navigation()
if loc is not None:

spawn_point.location = loc
ped_spawn_points.append(spawn_point)
# 创建用来存储行人,行人速度设置和行人控制器的list
walker_batch = []
walker_speed = []
walker_ai_batch = []
for j in range(number_of_walkers):
walker_bp = random.choice(ped_blueprints)
if walker_bp.has_attribute('is_invincible'):# 取消行人无敌状态
walker_bp.set_attribute('is_invincible', 'false')
if walker_bp.has_attribute('speed'):#设置走路速度
if random.random() > percentage_pedestrians_running:
walker_speed.append(walker_bp.get_attribute('speed').recommended_v
alues[1])
else:
walker_speed.append(walker_bp.get_attribute('speed').recommended_v
alues[2])
# 从可生成行人的生成点中随机选择并生成随机行人,将生成的行人添加到同一批
中
walker_batch.append(world.try_spawn_actor(walker_bp,
random.choice(ped_spawn_points)))
walker_ai_blueprint =
world.get_blueprint_library().find('controller.ai.walker')#行人行动逻
辑控制器
for walker in world.get_actors().filter('*pedestrian*'):#控制器添
加到代表批量控制器的列表中
walker_ai_batch.append(world.spawn_actor(walker_ai_blueprint,
carla.Transform(), walker))
for i in range(len(walker_ai_batch)):
walker_ai_batch[i].start()# 启动控制器
walker_ai_batch[i].go_to_location(world.get_random_location_from_n
avigation())# 通过控制器设置行人的目标点
walker_ai_batch[i].set_max_speed(float(walker_speed[i]))#
通过控制器设置行人的行走速度

world.set_pedestrians_cross_factor(percentage_pedestrians_crossing
)# 行人横穿马路
# pygame初始化用于显示
pygame.init()
display = pygame.display.set_mode(
(800,600),
pygame.HWSURFACE | pygame.DOUBLEBUF
)
spectator = world.get_spectator()#建立spectator对象
# 相机设置
camera_bp = blueprint_library.find('sensor.camera.rgb')#找到相机
的蓝图
camera_bp.set_attribute('image_size_x', '800')  # 设置图像宽度
camera_bp.set_attribute('image_size_y', '600')  # 设置图像高度
camera_transform = carla.Transform(carla.Location(x=1.5,
z=2.4))#设置相对位置,第一种,可以看正前方,单位:m
camera_transform = carla.Transform(carla.Location(x=-8, y=0,
z=3),#第二种,可以看全局
carla.Rotation(pitch=10,
yaw=0, roll=0))
camera = world.spawn_actor(camera_bp, camera_transform,
attach_to=ego_vehicle,
attachment_type=carla.AttachmentType.SpringArm)#安装到车上
# 创建并配置Lidar传感器
lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')  #
查找Lidar传感器的蓝图
lidar_bp.set_attribute('range', '100')  # 设置Lidar的检测范围为100
米
lidar_bp.set_attribute('rotation_frequency', '10')  # 设置Lidar
的旋转频率为10Hz
lidar_bp.set_attribute('channels', '32')  # 设置Lidar的通道数为32
lidar_bp.set_attribute('points_per_second', '56000')  # 设置每秒
的点数
lidar_transform = carla.Transform(carla.Location(x=0, z=2.5))
# Lidar相对于车辆的位置
lidar = world.spawn_actor(lidar_bp, lidar_transform,
attach_to=ego_vehicle)# 在车上安装Lidar传感器
def process_img(image):

"""处理图像并显示在Pygame窗口上"""
array = np.frombuffer(image.raw_data,
dtype=np.dtype("uint8"))
array = np.reshape(array, (image.height, image.width, 4))
# RGBA格式
array = array[:, :, :3]  # 取RGB,忽略A
array = array[:, :, ::-1]  # BGR转RGB
surface = pygame.surfarray.make_surface(array.swapaxes(0,
1))
display.blit(surface, (0, 0))
pygame.display.flip()
#camera.listen(lambda image:
image.save_to_disk(os.path.join('/home/wj/PycharmProjects/carla/out
put_pic', '%06d.png' % image.frame)))
def process_lidar(data):
"""处理Lidar数据并保存到文件"""
# 将lidar数据转换为numpy数组
points = np.copy(np.frombuffer(data.raw_data,
dtype=np.dtype('f4')))#将Lidar传感器的原始字节数据转换为一个包含所有点信息的
NumPy数组,每个点包含X, Y, Z坐标和反射强度,每个值都是一个32位浮点数。
points = np.reshape(points, (int(points.shape[0] / 4), 4))
# XYZ and intensity
# 打开文件(如果你希望每次覆盖文件,用'w'模式,如果希望追加数据用'a'模
式)
with open('lidar_data.txt', 'w') as lidar_file:
for point in points:
# 写入每个点的XYZI值
lidar_file.write('{} {} {} {}\n'.format(point[0],
point[1], point[2], point[3]))
camera.listen(lambda image: process_img(image))
lidar.listen(lambda data: process_lidar(data))
# 开始主循环
try:
while True:
world.tick()# 向服务器发送一个tick命令,使仿真进行一步
# 更新并显示图像
transform = ego_vehicle.get_transform()#获取车辆视角

spectator.set_transform(carla.Transform(transform.location +
carla.Location(z=40,x=0),#将观察视角安装在车辆高20,角度俯视
carla.Rotation(pitch=-90,yaw=0,roll=0)))
# 处理pygame事件
for event in pygame.event.get():
if event.type == pygame.QUIT:
return
time.sleep(0.05)# 这个sleep控制客户端与服务器的同步频率
finally:
print("清理other车辆...")
for vehicle in world.get_actors().filter('*vehicle*'):
vehicle.destroy()
print("other车辆清理完成")
print("清理行人控制器...")
for controller in
world.get_actors().filter('*controller*'):
controller.stop()  # 然后销毁控制器
print("行人控制器清理完成")
print("清理行人...")
for walker in walker_batch:  # 使用之前保存的行人列表来销毁行人
if walker is not None:  # 检查行人是否存在
walker.destroy()
print("行人清理完成")
print("关闭Pygame窗口...")
pygame.quit()
print("清理camera...")
camera.destroy()
print("camera清理完成")
print("清理lidar...")
lidar.stop()  # 停止Lidar数据监听
lidar.destroy()  # 销毁Lidar传感器
print("lidar清理完成")

3. spectator设 置
地图加载好后,视角会在观察者的默认位置,可以通过WASDQE来移动视角,也可以在代
码中设置观察者视角
当我们去观察仿真界面时,我们会发现视野并不会随车一起移动,所以经常会跟丢它。解决
这个问题的办法就是把spectator对准汽车
4.传 感 器
1.传 感 器 简 介
Carla中的传感器可以大致分为4类,分别为Camera,lidar,detector,other
if __name__ == '__main__':
try:
main()
except KeyboardInterrupt:
pass
finally:
print('结束仿真')
spectator = world.get_spectator()#获得世界的观察者
transform = spectator.get_transform()# 获得观察者的方位信息
#可以在此基础上设置新的方位
location = transform.location + carla.Location(x=-30,z=20)
rotation = carla.Rotation(pitch=-20, yaw=-20, roll=0)
new_transform = carla.Transform(location, rotation)
spectator.set_transform(new_transform)#完成设置
#还可以获取车辆视角
transform = ego_vehicle.get_transform()
spectator.set_transform(carla.Transform(transform.location +
carla.Location(z=20),#将观察视角安装在车辆高20,角度俯视
carla.Rotation(pitch=-90)))

传 感 器 蓝 图 输 出 功 能
Depth camera sensor.camera.depth carla.Image 编码每帧
每个像素
到相机的
距离,创
建深度
图,使用
灰度图保
存到磁
盘,精度
是毫米级
RGB camera sensor.camera.rgb carla.Image 最常用的
车载相
机,输出
一张清晰
的与肉眼
所见相似
的图像
Optical Flow   carla.Image 将画面中
每个图像
的移动渲
染出来
DVS camera sensor.camera.dvs carla.DVSEventArray 动态视觉
传感器,
作为事件
流异步测
量亮度强
度的变化
Semantic
segmentation
camera
sensor.camera.semantic_segmentation carla.Image 语义分割
相机,将
不同种类
物体以不
同颜色显
示
1.Camera
camera会在每次模拟环境更新 world.tick() 时以自身视角对模拟环境拍照进行记录,大部
分camera会输出一个 图像carla.Image,用户可以通过helper class carla.ColorConverter来
对返回的图像进行后处理。

传 感 器 蓝 图 输 出 功 能
Instance
segmentation
sensor
sensor.camera.instance_segmentation carla.Image 实例分割
相机,将
不同tag
和不同id
的物体以
不同颜色
显示
传 感 器 蓝 图 输 出 功 能
Collision
detector
sensor.other.collision carla.CollisionEvent per
collision
记录碰撞事
件
Lane
invasion
detector
sensor.other.lane_invasion carla.LaneInvasionEvent 记录换道事
件
Obstacle
detector
sensor.other.obstacle carla.ObstacleDetectionEvent
per obstacle
每当前方有
障碍物时,
就会注册一
个事件
2.detector
与camera不同,detector不会在每一次模拟环境更新时输出信息,detector只在它所绑定的
actor(一般为ehicle)触发特定事件时才会获取信息。
3.Lidar
Lidar传感器的输出数据类型也与camera完全不同。Lidar大类传感器下有两种传感器,分别
是ray_cast和ray_cast_semantic

传 感 器 蓝 图 输 出 功 能
LIDAR
sensor
sensor.lidar.ray_cast carla.LidarMeasurement per step 模拟使用
光线投射
实现的旋
转激光雷
达。这些
点是通过
为垂直
FOV 中分
布的每个
通道添加
激光来计
算的。通
过计算激
光雷达在
一帧中旋
转的水平
角度来模
拟旋转。
每通道每
步点数 =
每秒点数
/ (FPS *
通道数)
Semantic
LIDAR
sensor
sensor.lidar.ray_cast_semantic carla.SematnticLidarMeasurement
per step
相比激光
雷达,还
额外提供
语义信息
传 感 器 蓝 图 输 出 功 能
Radar
sensor
sensor.other.radar carla.RadarMeasurement
per step
传感器会创建一个圆锥视图,该
视图会转化为一个二维点图,显
示视线内的元素及其相对于传感
器的速度。这可用于塑造元素形
状并评估其运动和方向。
4.Other类
other类的传感器提供了其他各种各样子不同的功能,例如导航、物理特性测量。other类的
传感器和camera类类似,也是在每次模拟环境更新时获取信息。

传 感 器 蓝 图 输 出 功 能
GNSS
sensor
sensor.other.gnss carla.GNSSMeasurement
per step
获取当前所在位置(经纬度、高
度、时间等),计算方法是将度
量位置添加到 OpenDRIVE 地图
定义中定义的初始地理参考位
置。
IMU
sensor
sensor.other.imu carla.IMUMeasurement
per step
提供加速度计、陀螺仪和指南针
将为父对象检索的测量值。数据
是从对象的当前状态收集的。
5.绑 定 传 感 器
Carla提供了三种不同的 AttachmentType:
Rigid: 这种绑定方式是紧密固定被绑定物体与绑定物体的方法,是完全固定的绑定方式,
如果将相机绑定到车辆上,那么车辆颠簸等都会被传递到相机上,适合想要在仿真中获得准
确数据的情况。
SpringArm: 这种绑定方式会根据不同情况伸长或者缩短与被绑定物体的距离,就像弹簧
一样,适合想要获得没有抖动的平滑录像时使用。
SpringArmGhost: 这种绑定方和第二种方式很相似,但是这种方式不会进行碰撞检测,意
味着通过这个方式绑定的actor可以穿过墙体或者其他模型,同样也是适合想要获得没有抖
动的平滑录像时使用。0.9.14版 本 中 出 现
使用方法举例:
2.部 署 常 用 传 感 器
1.RGB Camera
Carla提供了非常多的可以设置的属性供我们自定义我们想要的相机效果,我们可以通过调
整各种属性来模拟现实中相机在各个不同环境条件下的反应,例如视角,快门速度等。官方
文档链接在这里:RGB camera
camera = world.spawn_actor(camera_bp, camera_transform,
attach_to=ego_vehicle,
attachment_type=carla.AttachmentType.SpringArm)

蓝 图 属 性 数 据 类 型 默 认 值 描 述
bloom_intensity float 0.675 镜头炫光强度,设置为0.0可以关闭
fov float 90.0 水平视角,单位:度
fstop float 1.4 光圈大小,fstop值越小光圈越大,景深越浅,一般
情况下最大光圈(即最小fstop值)为1.2
image_size_x int 800 图像宽度,单位:像素
image_size_y int 600 图像高度,单位:像素
iso float 100.0 感光度
gamma float 2.2 相机目标gamma值
lens_flare_intensity float 0.1 镜头鬼影强度,设置为0.0可以关闭
sensor_tick float 0.0 图像采集间隔,单位:tick
shutter_speed float 200.0 快门速度,单位 1/shutter_speed 秒
高 级 蓝 图 属 性 数 据 类 型 默 认 值 描 述
min_fstop float 1.2 镜头最大光圈
blade_count int 5 光圈叶片数量
exposure_mode str histogram 曝光模式,有 manual 和
histogram两种模式,详见 UE4
docs.
exposure_compensation float Linux:
+0.75
Windows:
0.0
曝光补偿,基于默认曝光亮度
进行调整 0没有调整, 负数为更
暗,正数为更亮
exposure_min_bright float 10.0 在曝光模式 exposure_mode:
"histogram"中使用。设定自动
曝光的最小亮度。需要大于0并
且小于等于
exposure_max_bright
Carla中 RGB相 机 有 着 如 下 的 基 本 设 定 , 一 般 情 况 下 我 们 对 于 基 本 设 定 进 行 调 整 就 能 够
满 足 我 们 对 于 传 感 器 的 自 定 义 要 求 , 注 意 进 行 属 性 设 定 需 要 对 于 生 成 所 用 蓝 图 进 行 设
定 , 设 定 属 性 需 要 在 生 成 之 前 , 生 成 后 就 无 法 更 改 属 性 了 。
通过在生成RGB相机之前调整相机蓝图中的这些属性,我们可以大致自定义出我们所需要的
相机效果,当然,如果有更细节的要求,Carla也提供了高级属性供我们设定:

高 级 蓝 图 属 性 数 据 类 型 默 认 值 描 述
exposure_max_bright float 12.0 在曝光模式 exposure_mode:
"histogram"中使用。设定自动
曝光的最大亮度。需要大于0并
且大于等于
exposure_min_bright
exposure_speed_up float 3.0 在曝光模式 exposure_mode:
"histogram"中,从暗场景切换
到亮场景时自动曝光数值的调
整速度
exposure_speed_down float 1.0 在曝光模式 exposure_mode:
"histogram"中,从亮场景切换
到暗场景时自动曝光数值的调
整速度
calibration_constant float 16.0 18% 反射率的校准常数
focal_distance float 1000.0 景深,焦点前后景物清晰的范
围,单位:cm (UE units)
blur_amount float 1.0 模糊强度
blur_radius float 0.0 1080p分辨率下的模糊半径(单
位:像素),根据与相机的距
离模拟大气散射
motion_blur_intensity float 0.45 运动模糊强度,范围: [0,1]
motion_blur_max_distortion float 0.35 最大扭曲度,因为运动所产生
的图像扭曲,单位:屏幕宽度
百分比
motion_blur_min_object_screen_size float 0.1 运动模糊应用大小限制,屏幕
宽度占比超过设定值的物体将
被应用运动模糊
slope float 0.88 S曲线斜率,控制影调对比度,
更大的斜率增加对比度,也使
整体亮度变暗, 范围: [0.0,
1.0]
toe float 0.55 黑色调整,范围: [0.0, 1.0]
shoulder float 0.26 白色调整: [0.0, 1.0]
black_clip float 0.0 黑色上限,不应调整, 范围:
[0.0, 1.0]

高 级 蓝 图 属 性 数 据 类 型 默 认 值 描 述
white_clip float 0.04 白色上限,不应调整, 范围:
[0.0, 1.0]
temp float 6500.0 白平衡调整, 白色: 白平衡设置
与环境光一致时 暖色: 当白平衡
设置比环境光线高时,整体颜
色偏黄 冷色: 当白平衡设置比
环境光线低时,整体颜色偏蓝
tint float 0.0 色温调整,调整青色和品红色
范围。应该与白平衡Temp属性
一起使用,以获得准确的颜
色,使相机图像看起来更自
然。
chromatic_aberration_intensity float 0.0 色差强度
chromatic_aberration_offset float 0.0 色差偏移,从色差处到画面中
心的距离
enable_postprocess_effects bool True 后处理效果开启选项
核心代码:
完整代码
camera_bp = blueprint_library.find('sensor.camera.rgb')#找到相机的蓝图
camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))#设
置相对位置,第一种,可以看正前方,单位:m
camera_transform = carla.Transform(carla.Location(x=-8, y=0, z=3),#
第二种,可以看全局
carla.Rotation(pitch=10,
yaw=0, roll=0))
camera = world.spawn_actor(camera_bp, camera_transform,
attach_to=ego_vehicle,
attachment_type=carla.AttachmentType.SpringArmGhost)#安装到车上
#camera.listen(lambda image:
image.save_to_disk(os.path.join('/home/wj/PycharmProjects/carla/out
put_pic', '%06d.png' % image.frame)))#保存图片
camera.listen(lambda image: process_img(image))#也可以通过pygame显示图
片
camera.destroy()#最后记得销毁

#coding=utf-8
import carla
import random
import time
def main():
client = carla.Client('localhost', 2000)
client.set_timeout(2.0)
world = client.get_world()
# 设置同步模式
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)
# 配置并启用traffic manager的同步模式
traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
blueprint_library = world.get_blueprint_library()
vehicle_bp =
random.choice(blueprint_library.filter('vehicle.audi*'))
spawn_point = random.choice(world.get_map().get_spawn_points())
vehicle = world.spawn_actor(vehicle_bp, spawn_point)
vehicle.set_autopilot(True,8000)
spectator = world.get_spectator()#建立spectator对象
# 创建RGB相机
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_transform = carla.Transform(carla.Location(x=1.5,
z=2.4))
camera = world.spawn_actor(camera_bp, camera_transform,
attach_to=vehicle)
# 设置保存图像的回调函数
camera.listen(lambda image: image.save_to_disk('_out/%06d.png'
% image.frame))
try:
while True:
world.tick()  # 同步模式下的tick调用
transform = vehicle.get_transform()#获取车辆视角

2.Lidar sensor
Lidar  sensor通过UE4引擎中的ray-casting模拟了一个旋转的激光雷达,传感器会根据设定
的通道数(channel)为每个通道添加一条射线并且计算每条射线的旋转角度来模拟出旋转的
激光雷达,通过每一次步都对每个射线进行ray-cast计算,最后传感器会得到一份点云图。
Lidar传感器会每步输出一个 carla.LidarMeasurement数据,这个数据中包含一个存储了在
1/FPS秒钟所有生成的点的信息的包,我们也可以将这个包含点的信息的包以list形式输出出
来:
Lidar传感器会输出一个4D点云图,XYZI,的前3个是x,y,z坐标,而第四个属性是激光密
度,强度(intensity)
为了模拟更加真实的激光雷达传感器,点云中的点会丢失,减少(drop off)以模拟现实中的
外部扰动,点的drop off总共由两部分组成,一部分是基础 General drop off,另一种是基
于intensity的 Instensity-based drop-off。 General drop off可以通过设定
dropoff_general_rate  来更改drop off比例,Instensity-based drop-off 可以通过更改上
下限: dropoff_zero_intensity  和 dropoff_intensity_limit  来更改drop off的比例。
除此之外,激光雷达还可以向输出结果中加入噪声来模拟真实的场景以使模拟仿真更加接近
现实。 下面我们看看激光雷达所提供的各 种 属 性 :
location = transform.location + carla.Location(x=-8,
y=0, z=3)
rotation = carla.Rotation(pitch=10, yaw=0, roll=0)
spectator.set_transform(carla.Transform(location,
rotation))
time.sleep(0.05)
finally:
# 清理并恢复设置
camera.destroy()
vehicle.destroy()
settings.synchronous_mode = False
world.apply_settings(settings)
if __name__ == '__main__':
main()
for location in lidar_measurement:
print(location)

蓝 图 属 性 数 据 类 型 默 认 值 描 述
channels int 32 激光射线数量
range float 10.0 激光雷达最大探测距离,单位:米
(CARLA 0.9.6或更早版本单位为厘米).
points_per_second int 56000 每秒所有激光所产生的点的数量
rotation_frequency float 10.0 激光雷达转动速率
upper_fov float 10.0 最上方激光的角度,单位:度
lower_fov float -30.0 最下方激光的角度,单位:度
horizontal_fov float 360.0 水平范围激光雷达检测范围,单位:度
atmosphere_attenuation_rate float 0.004 激光雷达衰减常数,控制每米的intensity
loss
dropoff_general_rate float 0.45 基础drop off率
dropoff_intensity_limit float 0.8 Instensity-based drop-off 上限
dropoff_zero_intensity float 0.4 Instensity-based drop-off 下限
sensor_tick float 0.0 传感器更新速率, 单位:ticks
noise_stddev float 0.0 噪声添加标准差
传 感 器 数 据 属 性 数 据 类 型 描 述
frame int 传感器获取数据时的帧编号(第几帧时捕捉
的画面)
timestamp double 从开始模拟到数据捕捉的模拟时间
transform carla.Transform 传感器在模拟环境下的位置以及角度
horizontal_angle float 当前帧激光雷达所在平面角度
channels int 通道数,激光数
get_point_count(channel) int 当前帧输入通道中点的数量
raw_data bytes 32bits 浮点数,存储每个点的X,Y,Z值等
输 出 数 据 属 性
激光雷达传感器所输出的数据是.ply文件,可以直接导入到meshlab中进行查看。在
Ubuntu上进行meshlab的安装也很简单:
sudo apt-get install meshlab
meshlab XXX.ply

完整代码
lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')  # 查找
Lidar传感器的蓝图
lidar_bp.set_attribute('range', '100')  # 设置Lidar的检测范围为100米
lidar_bp.set_attribute('rotation_frequency', '10')  # 设置Lidar的旋转
频率为10Hz
lidar_bp.set_attribute('channels', '32')  # 设置Lidar的通道数为32
lidar_bp.set_attribute('points_per_second', '56000')  # 设置每秒的点数
# 设置Lidar传感器相对于车辆的位置
lidar_transform = carla.Transform(carla.Location(x=0, z=2.5))  #
Lidar相对于车辆的位置
# 在车上安装Lidar传感器
lidar = world.spawn_actor(lidar_bp, lidar_transform,
attach_to=ego_vehicle)
# Lidar数据监听
lidar.listen(lambda data: process_lidar(data))
lidar.stop()  # 停止Lidar数据监听
lidar.destroy()  # 销毁Lidar传感器
#coding=utf-8

import carla
import random
import time
def main():
client = carla.Client('localhost', 2000)
client.set_timeout(2.0)
world = client.get_world()
# 设置同步模式
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)
# 配置并启用traffic manager的同步模式
traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
blueprint_library = world.get_blueprint_library()
vehicle_bp =
random.choice(blueprint_library.filter('vehicle.audi*'))
spawn_point = random.choice(world.get_map().get_spawn_points())
vehicle = world.spawn_actor(vehicle_bp, spawn_point)
vehicle.set_autopilot(True,8000)
spectator = world.get_spectator()#建立spectator对象
# 创建Lidar
lidar_bp =
world.get_blueprint_library().find('sensor.lidar.ray_cast')
lidar_bp.set_attribute('channels',str(64))
lidar_bp.set_attribute('points_per_second',str(90000))
lidar_bp.set_attribute('rotation_frequency',str(40))
lidar_bp.set_attribute('range',str(100))
lidar_transform = carla.Transform(carla.Location(x=0,z=2.5))
lidar = world.spawn_actor(lidar_bp,lidar_transform,
attach_to=vehicle)
lidar.listen(lambda data:data.save_to_disk('_out/%06d.ply' %
data.frame))
try:
while True:
world.tick()  # 同步模式下的tick调用

我们再完成一个实时显示激光雷达点云图像的程序,在pygame中显示x,y点云
transform = vehicle.get_transform()#获取车辆视角
location = transform.location + carla.Location(x=-8,
y=0, z=3)
rotation = carla.Rotation(pitch=10, yaw=0, roll=0)
spectator.set_transform(carla.Transform(location,
rotation))
time.sleep(0.05)
finally:
# 清理并恢复设置
lidar.destroy()
vehicle.destroy()
settings.synchronous_mode = False
world.apply_settings(settings)
if __name__ == '__main__':
main()
#coding=utf-8
import carla
import pygame
import numpy as np
import math
import random
import logging
def main():
# 连接CARLA服务器
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
vehicle = None  # 提前定义vehicle,确保变量在finally块中可用
lidar = None  # 同上,定义lidar
# 初始化pygame
pygame.init()
display_width, display_height = 800, 600
display = pygame.display.set_mode((display_width,
display_height))
pygame.display.set_caption("CARLA Lidar")

spawn_points = world.get_map().get_spawn_points()
ego_spawn_point = random.choice(spawn_points)
try:
# 同步模式设置
settings = world.get_settings()
settings.synchronous_mode = True# 启用同步模式
settings.fixed_delta_seconds = 0.05# 设置每一帧的时间,这里为
0.05秒
world.apply_settings(settings)# 应用设置
# 配置并启用traffic manager的同步模式
traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
# 获取蓝图
blueprint_library = world.get_blueprint_library()
vehicle_bp = blueprint_library.filter('model3')[0]
vehicle_blueprints =
blueprint_library.filter('vehicle.audi.*')
ego_spawn_point =
random.choice(world.get_map().get_spawn_points())
vehicle = world.spawn_actor(vehicle_bp, ego_spawn_point)
vehicle.set_autopilot(True,8000)
spawn_points.remove(ego_spawn_point)  # 从可用生成点列表中移除已
用点
spectator = world.get_spectator()#建立spectator对象
number_of_vehicles = 50
# 创建批量操作列表
batch = []
for i in range(min(number_of_vehicles, len(spawn_points))):
spawn_point = random.choice(spawn_points)  # 随机选择生成
点
vehicle_bp = random.choice(vehicle_blueprints)  # 随机选
择一辆车的蓝图
batch.append(carla.command.SpawnActor(vehicle_bp,
spawn_point))
spawn_points.remove(spawn_point)
# 执行批量操作

vehicles_id_list = []
for i, response in enumerate(client.apply_batch_sync(batch,
True)):
if response.error:
logging.error(response.error)
else:
print("Spawned Actor", response.actor_id)
vehicles_id_list.append(response.actor_id)
# 设置车辆自动驾驶
vehicle = world.get_actor(response.actor_id)
vehicle.set_autopilot(True,
traffic_manager.get_port())
# 设置激光雷达
lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')
lidar_bp.set_attribute('channels', '300')
lidar_range = 20
lidar_bp.set_attribute('range', str(lidar_range))
lidar_bp.set_attribute('rotation_frequency', '40')
lidar_bp.set_attribute('points_per_second', '56000')
lidar_location = carla.Location(0, 0, 2)
lidar_rotation = carla.Rotation(0, 0, 0)
lidar_transform = carla.Transform(lidar_location,
lidar_rotation)
lidar = world.spawn_actor(lidar_bp, lidar_transform,
attach_to=vehicle)
def lidar_to_image(lidar_data, image_width,
image_height,lidar_range):
# 将点云数据转换为2D平面图像的像素点
points = np.frombuffer(lidar_data.raw_data,
dtype=np.dtype('f4'))
if points.shape[0] % 4 != 0:
points = points[:-(points.shape[0] % 4)]
points = np.reshape(points, (int(points.shape[0] / 4),
4))
# 仅使用点的X和Y值
lidar_points = points[:, :2]
lidar_points = lidar_points.copy()
lidar_points *= min(image_width, image_height) / (2.0 *
lidar_range)  # 缩放点以适应图像尺寸

lidar_points += (0.5 * image_width, 0.5 * image_height)
# 调整点到图像中心
lidar_points = np.fabs(lidar_points)  # 避免负数索引
lidar_points = lidar_points.astype(np.int32)  # 转换为整
数
lidar_points = np.clip(lidar_points, 0,
min(image_width, image_height) - 1)  # 避免超出图像边界
# 创建一个空白图像
image = np.zeros((image_height, image_width, 3),
dtype=np.uint8)
# 在图像上绘制点云
for point in lidar_points:
if point[1] < image_height and point[0] <
image_width:
image[point[1], point[0], :] = 255  # 设置像素点
为白色
return image
# 函数用于处理激光雷达每一帧的数据
def process_lidar_data(lidar_data):
image = lidar_to_image(lidar_data, display_width,
display_height, lidar_range)
surface =
pygame.surfarray.make_surface(image.swapaxes(0, 1))
display.blit(surface, (0, 0))
lidar.listen(lambda data: process_lidar_data(data))
# 主循环
while True:
world.tick()
# 更新并显示图像
transform = vehicle.get_transform()#获取车辆视角
spectator.set_transform(carla.Transform(transform.location +
carla.Location(z=50,x=0),#将观察视角安装在车辆高20,角度俯视
carla.Rotation(pitch=-90,yaw=0,roll=0)))
for event in pygame.event.get():
if event.type == pygame.QUIT:

return
pygame.display.flip()
finally:
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
print('清理车辆和传感器')
for vehicle in world.get_actors().filter('*vehicle*'):
vehicle.destroy()
lidar.destroy()
pygame.quit()
print('完成.')
if __name__ == '__main__':
try:
main()
except KeyboardInterrupt:
pass
finally:
print('结束仿真')

蓝 图 属 性 数 据 类 型 默 认 描 述
noise_alt_bias float 0.0 海拔高度噪声模型中的平均参数
noise_alt_stddev float 0.0 海拔高度噪声模型中的标准偏差参数。
noise_lat_bias float 0.0 纬度噪声模型中的平均参数。
noise_lat_stddev float 0.0 纬度噪声模型中的标准偏差参数。
noise_lon_bias float 0.0 经度噪声模型中的平均参数。
noise_lon_stddev float 0.0 经度噪声模型中的标准偏差参数。
noise_seed int 0 伪随机数生成器的初始化程序。
sensor_tick float 0.0 传感器捕获之间的模拟秒数。
传 感 器 数 据 属 性 数 据 类 型 描 述
frame int 进行测量时的帧编号。
timestamp double 仿真时间步。
3.GNSS
获取对象当前的GNSS位置,这是通过将度量位置添加到 OpenDRIVE 地图定义中定义的初
始地理参考位置来计算的。

传 感 器 数 据 属 性 数 据 类 型 描 述
transform carla.Transform 测量时传感器在世界坐标中的位置和旋转。
latitude double 维度
longitude double 经度
altitude double 高度
完整代码如下,给车辆以10HZ的频率部署GNSS,并且以log的形式展示当前的经纬度高
度
#coding=utf-8
import carla
import random
import time
import logging
# 设置日志记录
logging.basicConfig(level=logging.INFO)
def main():
client = carla.Client('localhost', 2000)
client.set_timeout(2.0)
world = client.get_world()
# 设置同步模式
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)
# 配置并启用traffic manager的同步模式

traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
blueprint_library = world.get_blueprint_library()
vehicle_bp =
random.choice(blueprint_library.filter('vehicle.audi*'))
spawn_point = random.choice(world.get_map().get_spawn_points())
vehicle = world.spawn_actor(vehicle_bp, spawn_point)
vehicle.set_autopilot(True,8000)
spectator = world.get_spectator()#建立spectator对象
# 创建Lidar
gnss_bp =
world.get_blueprint_library().find('sensor.other.gnss')
gnss_bp.set_attribute('sensor_tick', '0.1')
gnss_sensor = world.spawn_actor(gnss_bp, carla.Transform(),
attach_to=vehicle)
gnss_sensor.listen(lambda data: logging.info('GNSS Latitude:
%f, Longitude: %f, Altitude: %f' % (data.latitude, data.longitude,
data.altitude)))
try:
while True:
world.tick()  # 同步模式下的tick调用
transform = vehicle.get_transform()#获取车辆视角
location = transform.location + carla.Location(x=-8,
y=0, z=3)
rotation = carla.Rotation(pitch=10, yaw=0, roll=0)
spectator.set_transform(carla.Transform(location,
rotation))
time.sleep(0.05)
finally:
# 清理并恢复设置
gnss_sensor.destroy()
vehicle.destroy()
settings.synchronous_mode = False
world.apply_settings(settings)
if __name__ == '__main__':
main()

蓝 图 属 性 类 型 默 认 值 描 述
noise_accel_stddev_x float 0.0 加速度(X 轴)噪声模型中的标准偏差参数。
noise_accel_stddev_y float 0.0 加速度(Y 轴)噪声模型中的标准偏差参数。
noise_accel_stddev_z float 0.0 加速度(Z 轴)噪声模型中的标准偏差参数。
noise_gyro_bias_x float 0.0 陀螺仪噪声模型中的平均参数(X 轴)。
noise_gyro_bias_y float 0.0 陀螺仪噪声模型中的平均参数(Y轴)。
noise_gyro_bias_z float 0.0 陀螺仪噪声模型中的平均参数(Z轴)。
noise_gyro_stddev_x float 0.0 陀螺仪噪声模型中的标准偏差参数(X 轴)。
noise_gyro_stddev_y float 0.0 陀螺仪噪声模型中的标准偏差参数(Y 轴)。
noise_gyro_stddev_z float 0.0 陀螺仪噪声模型中的标准偏差参数(Z 轴)。
noise_seed int 0 伪随机数生成器的初始化程序。
sensor_tick float 0.0 传感器捕获之间的模拟秒数
传 感 器 数 据 属 性 类 型 描 述
frame int 进行测量时的帧编号。
timestamp double 仿真时间步
transform carla.Transform 测量时传感器在世界坐标中的位置和旋转。
accelerometer carla.Vector3D 测量线性加速度(以 m/s^2 为单位)。
gyroscope carla.Vector3D 测量角速度(以 rad/sec 为单位)
compass float 以弧度为单位的方向。 UE 中的北为 (0.0, -1.0, 0.0)。
4.IMU
提供加速度计、陀螺仪和指南针将为父对象检索的测量值。数据是从对象的当前状态收集
的。
旋转角度的坐标以N方向为零度,E为90度,W为-90度,S偏E侧为+180度,S偏W侧为-180
度,CARLA的 odometry坐 标 系 与 真 实 世 界 的 坐 标 系 不 同 。 正 常 坐 标 系 是 上 北 下 南 , 左
西 右 东 , 而 CARLA里 面 是 上 北 下 南 , 左 东 右 西 ,如图所示:

完整代码如下,给车辆以10HZ的频率部署IMU,并且以log的形式展示当前的加速度,陀螺
仪偏差和朝向
#coding=utf-8
import carla
import random
import time
import logging
# 设置日志记录
logging.basicConfig(level=logging.INFO)
def main():
client = carla.Client('localhost', 2000)
client.set_timeout(2.0)
world = client.get_world()
# 设置同步模式
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)

# 配置并启用traffic manager的同步模式
traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
blueprint_library = world.get_blueprint_library()
vehicle_bp =
random.choice(blueprint_library.filter('vehicle.audi*'))
spawn_point = random.choice(world.get_map().get_spawn_points())
vehicle = world.spawn_actor(vehicle_bp, spawn_point)
vehicle.set_autopilot(True,8000)
spectator = world.get_spectator()#建立spectator对象
# 创建Lidar
imu_bp = blueprint_library.find('sensor.other.imu')
imu_bp.set_attribute('sensor_tick', '0.1')
imu_sensor = world.spawn_actor(imu_bp, carla.Transform(),
attach_to=vehicle)
imu_sensor.listen(lambda data: logging.info('IMU - Accel: %s,
Gyro: %s, Comp: %s' % (data.accelerometer, data.gyroscope,
data.compass)))
try:
while True:
world.tick()  # 同步模式下的tick调用
transform = vehicle.get_transform()#获取车辆视角
location = transform.location + carla.Location(x=-8,
y=0, z=3)
rotation = carla.Rotation(pitch=10, yaw=0, roll=0)
spectator.set_transform(carla.Transform(location,
rotation))
time.sleep(0.05)
finally:
# 清理并恢复设置
imu_sensor.destroy()
vehicle.destroy()
settings.synchronous_mode = False
world.apply_settings(settings)
if __name__ == '__main__':
main()

5.同 步 模 式 和 异 步 模 式
CARLA仿真器提供了两种模式来控制和运行仿真:异步模式和同步模式。这两种模式控制
着数据的流动和时间的流逝,对于不同的仿真需求和场景可能会选择不同的模式。同 步 与
异 步 的 正 确 设 置 与 否 将 直 接 决 定 最 终 拟 真 时 的 结 果 的 效 率 与 正 确 率 ,官网介绍https://c
arla.readthedocs.io/en/latest/adv_synchrony_timestep/#setting-synchronous-mode
时 间 步 长
Carla模拟世界中的时间和现实世界中的时间是不同的,模拟世界有着自己的时钟和时间,
由服务器控制,两个临近的模拟时刻之间模拟世界经过的时间我们称之为模 拟 时 间 步 长 。
服务器计算两个模拟时刻需要一些现实时间,计算两个模拟时刻所需的现实时间我们称之为
现 实 时 间 步 长 。现实时间步长可能会与模拟时间步长时长不同。现实步长由服务器的性能
以及场景的复杂程度决定,而模拟时间步长可以由使用者自行设定。服务器可能需要几毫秒
来计算两个模拟场景,而这两个模拟场景之间可能模拟世界已经经过了1秒,也就是说,模
拟时间步长为1s,我们可以根据我们的需求来设置为固定模拟时间步长或者可变模拟时间步
长。
可 变 时 间 步 长
CARLA的默认模式,模拟步骤之间经过的时间将是服务器计算所需时间。
当我们使用可变时间步长设定时,回放模拟就会变得复杂一些:    如果服务器使用可变时间
步长运行,那么时间步长将与原始模拟不同,对于缺失的步长的数据将使用记录的数据进行
插值,这可能会导致回放模拟结果与原始记录结果不同。    如果服务器被强制复现完全相同
的时间步长,尽管回放模拟的时间步长是相同的,但是由于服务器的性能波动或者差异,真
实世界时间将会不同,模拟将以奇怪的时间波动方式回放。   同时,使用可变时间步长也会
导致 浮 点 数 算 术 误 差 ,因为时间是连续变量,每个时间步长中间对于时间的浮点误差累积
可能会导致最终结果误差甚至错误,以至于无法重现回放模拟。
固 定 时 间 步 长
每个模拟步骤之间经过的时间保持恒定。如果将其设置为0.5秒,每秒将有两个模拟帧。使
用相同的时间增量对于从模拟中获取数据是最好的方式。
settings = world.get_settings()
settings.fixed_delta_seconds = None  # 设置可变时间步长
world.apply_settings(settings)

当我们使用固定时间步长设定时进行回放模拟将很容易,将服务器的时间步长设定被记录模
拟的时间步长即可。
物 理 子 步
指在每个仿真帧(或主步)中,物理引擎更新的次数。比如,如果每个仿真帧中物理引擎更
新两次,那么每个物理子步处理一半的帧时间。
这允许更精细的物理计算,可以更准确地模拟快速移动的对象或复杂的相互作用。
精 度 提 升 :通过增加子步数,物理仿真的精度可以提高,特别是对于高速运动或
者需要精确碰撞检测的场景。
稳 定 性 改 善 :在复杂或要求高的物理场景中,增加物理子步可以提高仿真的稳定
性,避免由于步长过大导致的物理计算错误。
在默认情况下物理子步是打开的,并且被设定为每个时间步长最大10个物理子步没,每个
物理子步最大为0.01秒。可以通过API调整这些设定:
当 启 用 同 步 模 式 时 , 我 们 设 定 模 拟 时 间 步 长 时 需 要 遵 循 以 下 条 件 来 保 证 物 理 模 拟 的 准
确 性 :
为了获得最佳的物理模拟,子步增量时间至少应低于 0.01666,理想情况下低于 0.01
下图展示了在固定模拟时间步长为0.04秒的模拟中,速度随物理时间步长的变化而变化。我
们可以看到,一旦物理时间步长超过0.01,速度的稳定性开始出现偏差,并且随着物理时间
步长的增加而加剧。
settings = world.get_settings()
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)
settings = world.get_settings() # 获取当前设定
settings.substepping = True #启用物理子步
settings.max_substep_delta_time = 0.01 # 将物理子步最大步长设定为0.01秒
settings.max_substeps = 10 # 设定每时间步长最多有10个物理子步
world.apply_settings(settings) # 应用设定
fixed_delta_seconds <= max_substep_delta_time * max_substeps

异 步 模 式 ( Asynchronous Mode)
异步模式是CARLA的默认设置,模拟的时间会根据真实时间自动推进,不需要用户干预。
在这种模式下:
模拟器会尽可能快地运行,不等待客户端的输入或命令。
每次模拟步骤完成后,物理和渲染更新会立即进行。
客户端(例如脚本或用户应用程序)可以以任何它们想要的频率运行和发送命令。
异步模式可能导致不确定的时间步长,因为模拟的速度会受到计算机性能和网络延
迟的影响。
异步模式适用于对实时性要求高的应用场景,比如交互式驾驶模拟或实时演示。
同 步 模 式 ( Synchronous Mode)
在同步模式下,仿真时间的推进由用户控制,这允许精确的时间步长控制和更可预测的结
果。在这种模式下:
用户(通常是客户端脚本)需要显式地告知仿真器进行下一个时间步长。
仿真器会等待客户端的信号后,才更新物理和渲染。
所有的传感器数据和仿真结果会在每个时间步长同步返回给客户端,确保数据的一
致性。
同步模式通常用于需要精确重现和控制的场景,如科学研究、数据收集或系统测
试。
同时运行多个client时,只能有一个client开启同步模式,因为server会对每个收到
的“ready to go”信息进行反应,多个client开启同步模式将会发送过多“ready to
go”信息导致同步失败

同步模式提供了对仿真的精确控制,但需要更复杂的客户端逻辑来管理时间步长的推进。
设置同步模式   在同步和异步模式之间切换只需要改变 settings.synchronous_mode的值即
可:
如 果 启 用 了 同 步 模 式 , 并 且 正 在 运 行 Traffic Manager, 则 Traffic Manager也 必 须 设 置
为 同 步 模 式 。
总 结
在进行仿真项目时,选择正确的模式对于实现项目目标至关重要:
如果你需要快速且流畅的仿真体验,并且对时间步长的精确度要求不高,异步模式
可能是更好的选择。
如果你需要进行精确的数据收集、重放或任何需要严格时间控制的测试,同步模式
将是必需的。
异 步 模 式  + 可 变 时 间 步 长 :  这是CARLA的默认状态。Server和client是异步的。
模拟时间会自动根据现实时间调整。注意进行回放模拟时需要考虑浮点数算术误差
和server之间可能存在的时间步长差异。
异 步 模 式  + 固 定 时 间 步 长 :  Server将尽可能快地运行。检索到的信息将与模拟中
的模拟时间被一一对应起来,所以回放模拟时不会产生浮点数算术误差。如果服务
器性能足够快,这种配置可以在较少的实际时间内模拟较长的模拟时间段。
同 步 模 式  + 固 定 时 间 步 长 :  Client将控制模拟进程。直到client发送信息后
Server才会计算下一步。当同步性和精确性很重要时,这是最佳模式。特别是在
client速度较慢或有多个传感器读取信息时。
在你设置了同步模式的client完成了它的任务准备停止/销毁时,千万别忘了将 世 界 设 置 回
异 步 模 式 ,否则server会因为找不到它的同步客户而卡死。
settings = world.get_settings()
settings.synchronous_mode = True  # 启用同步模式
world.apply_settings(settings)
traffic_manager= client.get_trafficmanager() # 获得当前的traffic
manager
traffic_manager.set_synchronous_mode(True) #将traffic manager设为同步
模式

设置同步模式的代码:
try:
.......
finally:
settings = world.get_settings()
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
# coding=utf-8
import sys
import carla
import random
import time
def main():
client = carla.Client('localhost', 2000)
client.set_timeout(2.0)
world = client.get_world()
# 获取仿真设置
settings = world.get_settings()
# 设置为同步模式
settings.synchronous_mode = True  # 启用同步模式
settings.fixed_delta_seconds = 0.05  # 设置每一帧的时间,这里为0.05
秒
# 应用设置
world.apply_settings(settings)
# ...[你的其他初始化代码,比如创建车辆、相机和Lidar等]...
camera = world.spawn_actor(blueprint, transform) # 生成传感器
image_queue = queue.Queue()
camera.listen(image_queue.put) # 将传感器画面放入队列中
try:
while True:
# 向服务器发送一个tick命令,使仿真进行一步
world.tick()

world.tick() 这 个 函 数 。 它 的 作 用 是 更 新 整 个 模 拟 世 界 。
动同步模式,让server等待客户的必要条件有三个:
1. settings.synchronous_mode = True
2. world.tick()
3. Thread Blocker(例 如 Queue)
同步模式下汽车要使用autopilot必须依附于开 启 同 步 模 式 的 traffic manager
同步可以运行代码:
image = image_queue.get() # 从队列中读取传感器画面
time.sleep(0.05)  # 这个sleep控制客户端与服务器的同步频率
finally:
# 退出前将仿真设置还原为非同步模式
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
# 销毁所有创建的actor
# ...[销毁代码]...
# coding=utf-8
import carla
import random
import time
import pygame
import numpy as np
def main():
client = carla.Client('localhost', 2000)#用户通过Client载体与
python API与仿真环境交互,所以我们第一部就是要创建Client
client.set_timeout(2.0)#设置一个timeout时间防止连接时间过久
world = client.get_world()#构建的Client来获取仿真世界(World)
# 同步模式设置
settings = world.get_settings()

settings.synchronous_mode = True# 启用同步模式
settings.fixed_delta_seconds = 0.05# 设置每一帧的时间,这里为0.05秒
world.apply_settings(settings)# 应用设置
# 配置并启用traffic manager的同步模式
traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
# 设置天气
weather = carla.WeatherParameters(cloudiness=100.0,
precipitation=0.0,
fog_density=10.0)
world.set_weather(weather)
# 获取蓝图库并设置车辆蓝图
blueprint_library = world.get_blueprint_library()#拿到所有物体的蓝
图
ego_vehicle_bp = blueprint_library.find('vehicle.mercedes-
benz.coupe')#找到奔驰的蓝图
ego_vehicle_bp.set_attribute('color', '0, 0, 200')#给车加上特定的
颜色
# 选择生成点并生成车辆
transform = random.choice(world.get_map().get_spawn_points())#
找到所有可以作为初始点的位置并随机选择一个
ego_vehicle = world.spawn_actor(ego_vehicle_bp, transform)#在这
个位置生成汽车
ego_vehicle.set_autopilot(True,8000)#autopliot
# pygame初始化用于显示
pygame.init()
display = pygame.display.set_mode(
(800,600),
pygame.HWSURFACE | pygame.DOUBLEBUF
)
spectator = world.get_spectator()#建立spectator对象
# 相机设置
camera_bp = blueprint_library.find('sensor.camera.rgb')#找到相机
的蓝图
camera_bp.set_attribute('image_size_x', '800')  # 设置图像宽度

camera_bp.set_attribute('image_size_y', '600')  # 设置图像高度
camera_transform = carla.Transform(carla.Location(x=1.5,
z=2.4))#设置相对位置,单位:m
camera = world.spawn_actor(camera_bp, camera_transform,
attach_to=ego_vehicle)#安装到车上
# 创建并配置Lidar传感器
lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')  #
查找Lidar传感器的蓝图
lidar_bp.set_attribute('range', '100')  # 设置Lidar的检测范围为100
米
lidar_bp.set_attribute('rotation_frequency', '10')  # 设置Lidar
的旋转频率为10Hz
lidar_bp.set_attribute('channels', '32')  # 设置Lidar的通道数为32
lidar_bp.set_attribute('points_per_second', '56000')  # 设置每秒
的点数
lidar_transform = carla.Transform(carla.Location(x=0, z=2.5))
# Lidar相对于车辆的位置
lidar = world.spawn_actor(lidar_bp, lidar_transform,
attach_to=ego_vehicle)# 在车上安装Lidar传感器
def process_img(image):
"""处理图像并显示在Pygame窗口上"""
array = np.frombuffer(image.raw_data,
dtype=np.dtype("uint8"))
array = np.reshape(array, (image.height, image.width, 4))
# RGBA格式
array = array[:, :, :3]  # 取RGB,忽略A
array = array[:, :, ::-1]  # BGR转RGB
surface = pygame.surfarray.make_surface(array.swapaxes(0,
1))
display.blit(surface, (0, 0))
pygame.display.flip()
#camera.listen(lambda image:
image.save_to_disk(os.path.join('/home/wj/PycharmProjects/carla/out
put_pic', '%06d.png' % image.frame)))
def process_lidar(data):
"""处理Lidar数据并保存到文件"""
# 将lidar数据转换为numpy数组
points = np.copy(np.frombuffer(data.raw_data,
dtype=np.dtype('f4')))#将Lidar传感器的原始字节数据转换为一个包含所有点信息的
NumPy数组,每个点包含X, Y, Z坐标和反射强度,每个值都是一个32位浮点数。

points = np.reshape(points, (int(points.shape[0] / 4), 4))
# XYZ and intensity
# 打开文件(如果你希望每次覆盖文件,用'w'模式,如果希望追加数据用'a'模
式)
with open('lidar_data.txt', 'w') as lidar_file:
for point in points:
# 写入每个点的XYZI值
lidar_file.write('{} {} {} {}\n'.format(point[0],
point[1], point[2], point[3]))
camera.listen(lambda image: process_img(image))
lidar.listen(lambda data: process_lidar(data))
# 开始主循环
try:
while True:
world.tick()# 向服务器发送一个tick命令,使仿真进行一步
# 更新并显示图像
transform = ego_vehicle.get_transform()#获取车辆视角
spectator.set_transform(carla.Transform(transform.location +
carla.Location(z=10,x=0),#将观察视角安装在车辆高20,角度俯视
carla.Rotation(pitch=-90,yaw=0,roll=0)))
# 处理pygame事件
for event in pygame.event.get():
if event.type == pygame.QUIT:
return
time.sleep(0.05)# 这个sleep控制客户端与服务器的同步频率
finally:
# 退出前将仿真设置还原为非同步模式
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
# 销毁所有创建的actor
camera.destroy()
ego_vehicle.destroy()
lidar.stop()  # 停止Lidar数据监听
lidar.destroy()  # 销毁Lidar传感器

6.Traffic Manager
Traffic Manager 简称TM,是仿真里用来控制NPC车辆行为的模块。它负责处理车辆的自动
驾驶功能,包括路径规划、避免碰撞、遵守交通规则等。Traffic Manager 旨在提供一个尽
可能逼真的交通模拟,包括车辆的各种行驶和交互行为。另外,在 同 步 模 式 下 , 设 置
AutoPilot的 车 辆 必 须 依 附 于 设 置 为 同 步 模 式 的 traffic manager才 能 跑 起 来 。
数 据 流 :
第 一 阶 段 :  Vehicle Registry.   首先Server端的Lifecycle管理器(ALSM)会扫描
simulation里所有的汽车、行人的信息,删除掉已经died的物体,然后Traffic
Manager会把部分车辆注册到自己旗下(至于哪些会被选中是由用户决定的), 这些
被选中的车辆的行为就会被该traffic  manager控制(可以有多个Traffic manager
同时存在,后面会详细讲述)
第 二 阶 段 : Localization Stage. In Memory Map这个外部模块会缓存整张地图的
拓扑结构以及每辆汽车的短期路线规划(实质上是一系列的waypoint),  TM在这一
阶段做的就是读取in memory map,把自己管辖的车辆的位置、路径规划存到内
部模块path buffer &  vehicle tracking(PBVT)里面,这样方便后面的函数快速便捷
读取相关信息。
第 三 阶 段 : Collision Stage. 这一阶段TM会根据每个管辖车辆的周边环境和他们
的路线规划来判断是否有潜在车祸可能,如果有的话会将此信息传递给motion
planner阶段。
第 四 阶 段 :  Traffic Light Stage. 与上一阶段类似,TM会探测每一辆车是否接近
红灯或路口,将信息传给下一阶段。
第 五 阶 段 :  Motion Planner. 将上个两阶段的信息整合到一起,制定每一辆所管
辖的车下一步的举动(比如变道、急刹或者正常行驶),设立下一个目标点,将该
点传给PID控制器,得到方向盘应该转动的角度和踩油门的力度、刹车的力度。
第 六 阶 段 : Send Command Array. 将上述每一辆车的控制命令一次性分发到每
辆车上,实现控制。
pygame.quit()
if __name__ == '__main__':
try:
main()
except KeyboardInterrupt:
pass
finally:
print('\ndone.')

项 目 描 述
常规 - 创建连接到端口的 TM 实例 - 检索连接 TM 的端口。
安全条件 - 设置最小跟车距离(停车时) - 设定速度百分比(相对于限速,例如限速60,
百分比设置为70,车速就为42) - 重置交通信号灯
碰撞管理 - 启用/禁用特定车辆之间的碰撞。 - 使车辆忽略所有其他车辆。 - 使车辆忽略所
有行人。 - 使车辆忽略所有交通信号灯。
变道 - 强制变道,忽略可能的碰撞。 - 启用/禁用特定车辆的变道行为。
混合物理
模式
- 启用/禁用混合物理模式。 - 更改启用物理运算的半径。
官方文档简单总结的traffic manager的API效果
案例代码,同步模式下批量生成指定数量的汽车并设为自动驾驶,任务完成后,批量销毁
traffic_manager.set_global_distance_to_leading_vehicle(2.0)  # 设置
前车距离
traffic_manager.global_percentage_speed_difference(80)  # 原来速度的
80%
traffic_manager.set_hybrid_physics_mode(True)#附近一定范围的车辆会开启物
理特性。所谓的物理特性就是在运动时会考虑一些真实的物理限制,比如轮胎摩擦、道路曲率
等混合物理模式就是为了减少计算消耗,只让ego-vehicle附近的交通更具有真实性,注意只
有在存在主车(即有车辆的属性被设置为hero时)混合物理模式才能生效
blueprint.set_attribute('role_name', 'hero' )
# 设置种子,以便必要时行为可以重复
traffic_manager.set_random_device_seed(0)
random.seed(0)
# coding=utf-8
import carla
import random
import time
import pygame
import numpy as np
import logging
def main():
client = carla.Client('localhost', 2000)#用户通过Client载体与
python API与仿真环境交互,所以我们第一部就是要创建Client
client.set_timeout(2.0)#设置一个timeout时间防止连接时间过久
world = client.get_world()#构建的Client来获取仿真世界(World)

# 同步模式设置
settings = world.get_settings()
settings.synchronous_mode = True# 启用同步模式
settings.fixed_delta_seconds = 0.05# 设置每一帧的时间,这里为0.05秒
world.apply_settings(settings)# 应用设置
# 配置并启用traffic manager的同步模式
traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
# 设置Traffic Manager的全局属性
traffic_manager.set_global_distance_to_leading_vehicle(3.0)  #
保持至少3米距离
#traffic_manager.set_hybrid_physics_mode(True)  # 混合物理模式
traffic_manager.global_percentage_speed_difference(-50)  #100
表示车辆将以100%的默认速度行驶,即不改变速度。80 表示车辆将以默认速度的80%行驶,
即速度减慢。-20 会使车辆速度增加20%。
# 设置天气
weather = carla.WeatherParameters(cloudiness=100.0,
precipitation=0.0,
fog_density=10.0)
world.set_weather(weather)
# 获取蓝图库并设置ego_vehicle蓝图
blueprint_library = world.get_blueprint_library()#拿到所有物体的蓝
图
ego_vehicle_bp = blueprint_library.find('vehicle.mercedes-
benz.coupe')#找到奔驰的蓝图
ego_vehicle_bp.set_attribute('color', '0, 0, 200')#给车加上特定的
颜色
# 获取生成点
spawn_points = world.get_map().get_spawn_points()
ego_spawn_point = random.choice(spawn_points)  # 随机选择一个初始
生成点
# 选择生成点并生成车辆
ego_vehicle = world.spawn_actor(ego_vehicle_bp,
ego_spawn_point)#在这个位置生成汽车
ego_vehicle.set_autopilot(True,8000)#autopliot

# 获取车辆蓝图
blueprint_library = world.get_blueprint_library()
vehicle_blueprints = blueprint_library.filter('vehicle.*')
spawn_points.remove(ego_spawn_point)  # 从可用生成点列表中移除已用点
number_of_vehicles = 50
# 创建批量操作列表
batch = []
for i in range(min(number_of_vehicles, len(spawn_points))):
spawn_point = random.choice(spawn_points)  # 随机选择生成点
vehicle_bp = random.choice(vehicle_blueprints)  # 随机选择一
辆车的蓝图
batch.append(carla.command.SpawnActor(vehicle_bp,
spawn_point))
spawn_points.remove(spawn_point)
# 执行批量操作
vehicles_id_list = []
for i, response in enumerate(client.apply_batch_sync(batch,
True)):
if response.error:
logging.error(response.error)
else:
print("Spawned Actor", response.actor_id)
vehicles_id_list.append(response.actor_id)
# 设置车辆自动驾驶
vehicle = world.get_actor(response.actor_id)
vehicle.set_autopilot(True, traffic_manager.get_port())
# pygame初始化用于显示
pygame.init()
display = pygame.display.set_mode(
(800,600),
pygame.HWSURFACE | pygame.DOUBLEBUF
)
spectator = world.get_spectator()#建立spectator对象
# 相机设置

camera_bp = blueprint_library.find('sensor.camera.rgb')#找到相机
的蓝图
camera_bp.set_attribute('image_size_x', '800')  # 设置图像宽度
camera_bp.set_attribute('image_size_y', '600')  # 设置图像高度
camera_transform = carla.Transform(carla.Location(x=1.5,
z=2.4))#设置相对位置,单位:m
camera = world.spawn_actor(camera_bp, camera_transform,
attach_to=ego_vehicle)#安装到车上
# 创建并配置Lidar传感器
lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')  #
查找Lidar传感器的蓝图
lidar_bp.set_attribute('range', '100')  # 设置Lidar的检测范围为100
米
lidar_bp.set_attribute('rotation_frequency', '10')  # 设置Lidar
的旋转频率为10Hz
lidar_bp.set_attribute('channels', '32')  # 设置Lidar的通道数为32
lidar_bp.set_attribute('points_per_second', '56000')  # 设置每秒
的点数
lidar_transform = carla.Transform(carla.Location(x=0, z=2.5))
# Lidar相对于车辆的位置
lidar = world.spawn_actor(lidar_bp, lidar_transform,
attach_to=ego_vehicle)# 在车上安装Lidar传感器
def process_img(image):
"""处理图像并显示在Pygame窗口上"""
array = np.frombuffer(image.raw_data,
dtype=np.dtype("uint8"))
array = np.reshape(array, (image.height, image.width, 4))
# RGBA格式
array = array[:, :, :3]  # 取RGB,忽略A
array = array[:, :, ::-1]  # BGR转RGB
surface = pygame.surfarray.make_surface(array.swapaxes(0,
1))
display.blit(surface, (0, 0))
pygame.display.flip()
#camera.listen(lambda image:
image.save_to_disk(os.path.join('/home/wj/PycharmProjects/carla/out
put_pic', '%06d.png' % image.frame)))
def process_lidar(data):
"""处理Lidar数据并保存到文件"""
# 将lidar数据转换为numpy数组

points = np.copy(np.frombuffer(data.raw_data,
dtype=np.dtype('f4')))#将Lidar传感器的原始字节数据转换为一个包含所有点信息的
NumPy数组,每个点包含X, Y, Z坐标和反射强度,每个值都是一个32位浮点数。
points = np.reshape(points, (int(points.shape[0] / 4), 4))
# XYZ and intensity
# 打开文件(如果你希望每次覆盖文件,用'w'模式,如果希望追加数据用'a'模
式)
with open('lidar_data.txt', 'w') as lidar_file:
for point in points:
# 写入每个点的XYZI值
lidar_file.write('{} {} {} {}\n'.format(point[0],
point[1], point[2], point[3]))
camera.listen(lambda image: process_img(image))
lidar.listen(lambda data: process_lidar(data))
# 开始主循环
try:
while True:
world.tick()# 向服务器发送一个tick命令,使仿真进行一步
# 更新并显示图像
transform = ego_vehicle.get_transform()#获取车辆视角
spectator.set_transform(carla.Transform(transform.location +
carla.Location(z=40,x=0),#将观察视角安装在车辆高20,角度俯视
carla.Rotation(pitch=-90,yaw=0,roll=0)))
# 处理pygame事件
for event in pygame.event.get():
if event.type == pygame.QUIT:
return
time.sleep(0.05)# 这个sleep控制客户端与服务器的同步频率
finally:
# 退出前将仿真设置还原为非同步模式
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
# 销毁所有创建的actor

7.手 写 一 个 控 制 车 辆 的 脚 本
在这里总结一下之前学过的加载地图、同步设置、交通管理器设置、生成车辆、配置传感器
(这里只配置了相机),此外增加一个利用pygame来控制键盘从而控制我们车辆行走的程
序,新知识点是关于pygame的使用,包括车辆的控制和展示相机拍到的画面。
首先还是完成基础环境,加载地图,同步设置,交通管理器设置,生成多辆自动驾驶汽车,
以及给ego车辆安装相机等操作
print("清理ego车辆...")
ego_vehicle.destroy()
print("清理other车辆...")
for vid in vehicles_id_list:
vehicle = world.get_actor(vid)
if vehicle is not None:
vehicle.destroy()
print("清理camera...")
camera.destroy()
print("清理lidar...")
lidar.stop()  # 停止Lidar数据监听
lidar.destroy()  # 销毁Lidar传感器
print("关闭Pygame窗口...")
pygame.quit()
if __name__ == '__main__':
try:
main()
except KeyboardInterrupt:
pass
finally:
print('结束仿真')
def main():
client = carla.Client('localhost', 2000)#用户通过Client载体与
python API与仿真环境交互,所以我们第一部就是要创建Client
client.load_world('Town03')#选择加载的地图,03是默认的
client.set_timeout(5.0)#设置一个timeout时间防止连接时间过久
world = client.get_world()#构建的Client来获取仿真世界(World)

# 同步模式设置
settings = world.get_settings()
settings.synchronous_mode = True# 启用同步模式
settings.fixed_delta_seconds = 0.05# 设置每一帧的时间,这里为0.05秒
world.apply_settings(settings)# 应用设置
# 配置并启用traffic manager的同步模式
traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
# 设置种子,以便必要时行为可以重复
traffic_manager.set_random_device_seed(0)
random.seed(0)
# 获取蓝图库并设置ego_vehicle蓝图
ego_vehicle_bp =
world.get_blueprint_library().find('vehicle.mercedes-benz.coupe')#
找到奔驰的蓝图
ego_vehicle_bp.set_attribute('color', '0, 0, 200')#给车加上特定的
颜色
ego_vehicle_bp.set_attribute('role_name', 'hero')# 设置主车蓝图的
属性中的角色名
# 获取生成点
spawn_points = world.get_map().get_spawn_points()
ego_spawn_point = random.choice(spawn_points)  # 随机选择一个初始
生成点
# 选择生成点并生成车辆
ego_vehicle = world.spawn_actor(ego_vehicle_bp,
ego_spawn_point)#在这个位置生成汽车
ego_vehicle.set_autopilot(True,8000)#autopliot
# 获取车辆蓝图
blueprint_library = world.get_blueprint_library()
vehicle_blueprints = blueprint_library.filter('vehicle.audi.*')
spawn_points.remove(ego_spawn_point)  # 从可用生成点列表中移除已用点
# 创建车辆批量操作列表
number_of_vehicles = 50
batch = []

接着是利用pygame对键盘进行监听,上下左右控制油门转角,回车切换自动驾驶或手动
for i in range(min(number_of_vehicles, len(spawn_points))):
spawn_point = random.choice(spawn_points)  # 随机选择生成点
vehicle_bp = random.choice(vehicle_blueprints)  # 随机选择一
辆车的蓝图
batch.append(carla.command.SpawnActor(vehicle_bp,
spawn_point))
spawn_points.remove(spawn_point)
# 执行批量操作
other_vehicle_list = []
vehicles_id_list = []
for i, response in enumerate(client.apply_batch_sync(batch,
True)):
if response.error:
logging.error(response.error)
else:
vehicles_id_list.append(response.actor_id)
# 设置车辆自动驾驶
vehicle = world.get_actor(response.actor_id)
other_vehicle_list.append(vehicle)
vehicle.set_autopilot(True, traffic_manager.get_port())
# 设置观察者视角
spectator = world.get_spectator()#建立spectator对象
# 相机设置
camera_bp = blueprint_library.find('sensor.camera.rgb')#找到相机
的蓝图
camera_transform = carla.Transform(carla.Location(x=-5, y=0,
z=3),#第二种,可以看全局
carla.Rotation(pitch=-20, yaw=0, roll=0))
camera = world.spawn_actor(camera_bp,
camera_transform,attach_to=ego_vehicle)#安装到车上
def parse_control(self, event):
if event.type == pygame.KEYDOWN:
# 当按下回车键时切换自动驾驶状态
if event.key == pygame.K_RETURN:

将控制变量转化为具体的控制量,并控制车辆
self._autopilot = not self._autopilot
self._vehicle.set_autopilot(self._autopilot)
# 按下方向键上键时将油门属性设定为True
if event.key == pygame.K_UP:
self._throttle = True
# 按下方向键下键时将刹车属性设定为True
if event.key == pygame.K_DOWN:
self._brake = True
# 按下方向键右键时将方向盘属性设定为1
if event.key == pygame.K_RIGHT:
self._steer = 1
# 按下方向键左键时将方向盘属性设定为-1
if event.key == pygame.K_LEFT:
self._steer = -1
# 抬起按键时将属性重设为默认值
if event.type == pygame.KEYUP:
if event.key == pygame.K_UP:
self._throttle = False
if event.key == pygame.K_DOWN:
self._brake = False
self._control.reverse = False
if event.key == pygame.K_RIGHT:
self._steer = None
if event.key == pygame.K_LEFT:
self._steer = None
def process_control(self):
if self._throttle:
self._control.throttle = min(self._control.throttle +
0.05, 1)
self._control.gear = 1
self._control.brake = False
elif not self._brake:
self._control.throttle = 0.0
if self._brake:
# 当按住方向下键并且车辆处于静止状态,切换到倒车档位并加速
velocity = self._vehicle.get_velocity()

在主循环监听控制量,并且通过Tab键来切换自车,并将相机绑定到车辆
if math.sqrt(velocity.x**2 + velocity.y**2 +
velocity.z**2) < 0.01 and not self._control.reverse:
self._control.brake = 0.0
self._control.gear = 1
self._control.reverse = True
self._control.throttle = min(self._control.throttle
+ 0.1, 1)
elif self._control.reverse:
self._control.throttle = min(self._control.throttle
+ 0.1, 1)
else:
self._control.throttle = 0.0
self._control.brake = min(self._control.brake +
0.3, 1)
else:
self._control.brake = 0.0
if self._steer is not None:
if self._steer == 1:
self._steer_cache += 0.03
if self._steer == -1:
self._steer_cache -= 0.03
min(0.7, max(-0.7, self._steer_cache))
self._control.steer = round(self._steer_cache,1)
else:
if self._steer_cache > 0.0:
self._steer_cache *= 0.2
if self._steer_cache < 0.0:
self._steer_cache *= 0.2
if 0.01 > self._steer_cache > -0.01:
self._steer_cache = 0.0
self._control.steer = round(self._steer_cache,1)
# 将存储在self._control的控制信息应用
self._vehicle.apply_control(self._control)
# 监听按键信息
for event in pygame.event.get():
# 窗口关闭则退出循环

最后记得关闭程序前清理,以及退出同步模式
if event.type == pygame.QUIT:
crashed = True
# 将监听到的按键信息转化成控制信息
controlObject.parse_control(event)
if event.type == pygame.KEYUP:
# 按下tab键切换到其他车辆
if event.key == pygame.K_TAB:
ego_vehicle.set_autopilot(True)
ego_vehicle =
random.choice(other_vehicle_list)
# 确保车辆仍存活
if ego_vehicle.is_alive:
# 清除原本摄像头
camera.stop()
camera.destroy()
# 生成新摄像头并绑定到新主车上
controlObject =
ControlObject(ego_vehicle)
camera = world.spawn_actor(camera_bp,
camera_transform, attach_to=ego_vehicle)
camera.listen(lambda image:
pygame_callback(image, renderObject))
finally:
# 退出前将仿真设置还原为非同步模式
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
print("清理other车辆...")
for vehicle in world.get_actors().filter('*vehicle*'):
vehicle.destroy()
print("other车辆清理完成")
print("关闭Pygame窗口...")
pygame.quit()
print("清理camera...")

完整代码如下:
camera.destroy()
print("camera清理完成")
#coding=utf-8
import carla
import random
import time
import pygame
import numpy as np
import logging
import math
def pygame_callback(data,obj):# 相机传感器回调,将相机的原始数据重塑为2D
RGB,并应用于PyGame表面
img = np.reshape(np.copy(data.raw_data), (data.height,
data.width, 4))
img = img[:,:,:3]
img = img[:, :, ::-1]
obj.surface = pygame.surfarray.make_surface(img.swapaxes(0,1))
# 渲染物体
class RenderObject(object):
def __init__(self, width, height):
init_image = np.random.randint(0,255,
(height,width,3),dtype='uint8')
self.surface =
pygame.surfarray.make_surface(init_image.swapaxes(0,1))
class ControlObject(object):
def __init__(self, veh):
# Conrol parameters to store the control state
self._vehicle = veh
self._steer = 0
self._throttle = False
self._brake = False
self._steer = None
self._steer_cache = 0
self._control = carla.VehicleControl()
self._autopilot = True

# 检测键盘输入并且根据输入来设定主车各个控制属性的状态
def parse_control(self, event):
if event.type == pygame.KEYDOWN:
# 当按下回车键时切换自动驾驶状态
if event.key == pygame.K_RETURN:
self._autopilot = not self._autopilot
self._vehicle.set_autopilot(self._autopilot)
# 按下方向键上键时将油门属性设定为True
if event.key == pygame.K_UP:
self._throttle = True
# 按下方向键下键时将刹车属性设定为True
if event.key == pygame.K_DOWN:
self._brake = True
# 按下方向键右键时将方向盘属性设定为1
if event.key == pygame.K_RIGHT:
self._steer = 1
# 按下方向键左键时将方向盘属性设定为-1
if event.key == pygame.K_LEFT:
self._steer = -1
# 抬起按键时将属性重设为默认值
if event.type == pygame.KEYUP:
if event.key == pygame.K_UP:
self._throttle = False
if event.key == pygame.K_DOWN:
self._brake = False
self._control.reverse = False
if event.key == pygame.K_RIGHT:
self._steer = None
if event.key == pygame.K_LEFT:
self._steer = None
# 将当前控制属性转化为carla.VehicleControl()的控制信息以应用
def process_control(self):
if self._throttle:
self._control.throttle = min(self._control.throttle +
0.05, 1)
self._control.gear = 1
self._control.brake = False
elif not self._brake:
self._control.throttle = 0.0

if self._brake:
# 当按住方向下键并且车辆处于静止状态,切换到倒车档位并加速
velocity = self._vehicle.get_velocity()
if math.sqrt(velocity.x**2 + velocity.y**2 +
velocity.z**2) < 0.01 and not self._control.reverse:
self._control.brake = 0.0
self._control.gear = 1
self._control.reverse = True
self._control.throttle = min(self._control.throttle
+ 0.1, 1)
elif self._control.reverse:
self._control.throttle = min(self._control.throttle
+ 0.1, 1)
else:
self._control.throttle = 0.0
self._control.brake = min(self._control.brake +
0.3, 1)
else:
self._control.brake = 0.0
if self._steer is not None:
if self._steer == 1:
self._steer_cache += 0.03
if self._steer == -1:
self._steer_cache -= 0.03
min(0.7, max(-0.7, self._steer_cache))
self._control.steer = round(self._steer_cache,1)
else:
if self._steer_cache > 0.0:
self._steer_cache *= 0.2
if self._steer_cache < 0.0:
self._steer_cache *= 0.2
if 0.01 > self._steer_cache > -0.01:
self._steer_cache = 0.0
self._control.steer = round(self._steer_cache,1)
# 将存储在self._control的控制信息应用
self._vehicle.apply_control(self._control)
def main():

client = carla.Client('localhost', 2000)#用户通过Client载体与
python API与仿真环境交互,所以我们第一部就是要创建Client
client.load_world('Town03')#选择加载的地图,03是默认的
client.set_timeout(5.0)#设置一个timeout时间防止连接时间过久
world = client.get_world()#构建的Client来获取仿真世界(World)
# 同步模式设置
settings = world.get_settings()
settings.synchronous_mode = True# 启用同步模式
settings.fixed_delta_seconds = 0.05# 设置每一帧的时间,这里为0.05秒
world.apply_settings(settings)# 应用设置
# 配置并启用traffic manager的同步模式
traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(True)
# 设置种子,以便必要时行为可以重复
traffic_manager.set_random_device_seed(0)
random.seed(0)
# 获取蓝图库并设置ego_vehicle蓝图
ego_vehicle_bp =
world.get_blueprint_library().find('vehicle.mercedes-benz.coupe')#
找到奔驰的蓝图
ego_vehicle_bp.set_attribute('color', '0, 0, 200')#给车加上特定的
颜色
ego_vehicle_bp.set_attribute('role_name', 'hero')# 设置主车蓝图的
属性中的角色名
# 获取生成点
spawn_points = world.get_map().get_spawn_points()
ego_spawn_point = random.choice(spawn_points)  # 随机选择一个初始
生成点
# 选择生成点并生成车辆
ego_vehicle = world.spawn_actor(ego_vehicle_bp,
ego_spawn_point)#在这个位置生成汽车
ego_vehicle.set_autopilot(True,8000)#autopliot
# 获取车辆蓝图
blueprint_library = world.get_blueprint_library()
vehicle_blueprints = blueprint_library.filter('vehicle.audi.*')

spawn_points.remove(ego_spawn_point)  # 从可用生成点列表中移除已用点
# 创建车辆批量操作列表
number_of_vehicles = 50
batch = []
for i in range(min(number_of_vehicles, len(spawn_points))):
spawn_point = random.choice(spawn_points)  # 随机选择生成点
vehicle_bp = random.choice(vehicle_blueprints)  # 随机选择一
辆车的蓝图
batch.append(carla.command.SpawnActor(vehicle_bp,
spawn_point))
spawn_points.remove(spawn_point)
# 执行批量操作
other_vehicle_list = []
vehicles_id_list = []
for i, response in enumerate(client.apply_batch_sync(batch,
True)):
if response.error:
logging.error(response.error)
else:
vehicles_id_list.append(response.actor_id)
# 设置车辆自动驾驶
vehicle = world.get_actor(response.actor_id)
other_vehicle_list.append(vehicle)
vehicle.set_autopilot(True, traffic_manager.get_port())
# 设置观察者视角
spectator = world.get_spectator()#建立spectator对象
# 相机设置
camera_bp = blueprint_library.find('sensor.camera.rgb')#找到相机
的蓝图
camera_transform = carla.Transform(carla.Location(x=-5, y=0,
z=3),#第二种,可以看全局
carla.Rotation(pitch=-20, yaw=0, roll=0))
camera = world.spawn_actor(camera_bp,
camera_transform,attach_to=ego_vehicle)#安装到车上
# 获得相机画面尺寸

image_w = camera_bp.get_attribute("image_size_x").as_int()
image_h = camera_bp.get_attribute("image_size_y").as_int()
# 初始化渲染的物体和控制的物体
renderObject = RenderObject(image_w, image_h)
controlObject = ControlObject(ego_vehicle)
# 设定camera读取数据后调用回调函数
camera.listen(lambda image: pygame_callback(image,
renderObject))
# pygame初始化用于显示
pygame.init()
gameDisplay = pygame.display.set_mode((image_w,image_h),
pygame.HWSURFACE | pygame.DOUBLEBUF)
gameDisplay.fill((0,0,0))
gameDisplay.blit(renderObject.surface, (0,0))
pygame.display.flip()
crashed = False
# 开始主循环
try:
while not crashed:
world.tick()# 向服务器发送一个tick命令,使仿真进行一步
# 更新pygame现实
gameDisplay.blit(renderObject.surface, (0,0))
pygame.display.flip()
# 应用当前控制状态
controlObject.process_control()
# 监听按键信息
for event in pygame.event.get():
# 窗口关闭则退出循环
if event.type == pygame.QUIT:
crashed = True
# 将监听到的按键信息转化成控制信息
controlObject.parse_control(event)
if event.type == pygame.KEYUP:
# 按下tab键切换到其他车辆
if event.key == pygame.K_TAB:
ego_vehicle.set_autopilot(True)
ego_vehicle =
random.choice(other_vehicle_list)
# 确保车辆仍存活

if ego_vehicle.is_alive:
# 清除原本摄像头
camera.stop()
camera.destroy()
# 生成新摄像头并绑定到新主车上
controlObject =
ControlObject(ego_vehicle)
camera = world.spawn_actor(camera_bp,
camera_transform, attach_to=ego_vehicle)
camera.listen(lambda image:
pygame_callback(image, renderObject))
# 更新pygame窗口
gameDisplay.fill((0,0,0))
gameDisplay.blit(renderObject.surface,
(0,0))
pygame.display.flip()
finally:
# 退出前将仿真设置还原为非同步模式
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
print("清理other车辆...")
for vehicle in world.get_actors().filter('*vehicle*'):
vehicle.destroy()
print("other车辆清理完成")
print("关闭Pygame窗口...")
pygame.quit()
print("清理camera...")
camera.destroy()
print("camera清理完成")
if __name__ == '__main__':
try:
main()
except KeyboardInterrupt:
pass

8.automatic_control解 析
这个脚本是一个CARLA中的全功能自动控制仿真。它设置环境、车辆、控制和传感器,然
后运行仿真,允许通过键盘控制进行交互,并在屏幕上显示仿真数据。用户可以通过不同的
参数自定义脚本,并将其作为在CARLA模拟器中进一步实验自动驾驶算法的基础。
BehaviorAgent
前面介绍了通过蓝图生成车辆,在此基础上,进一步介绍BehaviorAgent  类,相当于车辆
的大脑,决定车辆的行为方式。在CARLA中,BehaviorAgent  类通常提供不同的驾驶行为
或风格,包括"cautious"(谨慎)、"normal"(正常)或"aggressive"(侵略)等。这些行为
风格会影响代理在模拟环境中的驾驶方式,例如限速、与前车保持的安全时间、遵守交通规
则等。当你初始化一个BehaviorAgent时,你可以根据需要的驾驶风格传递一个字符串参
数。根据这个参数,BehaviorAgent  将调整其内部设置以模拟不同的行为。以下是如何根
据不同的驾驶风格字符串初始化BehaviorAgent的简单例子:
以下是如何使用BehaviorAgent的简单例子:
finally:
print('结束仿真')
from agents.navigation.behavior_agent import BehaviorAgent
# 初始化CARLA世界和车辆...
# 根据用户输入选择不同的驾驶风格
behavior_style = input("请输入驾驶风格 (cautious, normal, aggressive):
")
# 创建BehaviorAgent
agent = BehaviorAgent(vehicle, behavior=behavior_style)
# 其余的仿真代码...
import carla
import random
def main():
# 连接到CARLA服务器
client = carla.Client('localhost', 2000)

client.set_timeout(10.0)
# 获取CARLA世界
world = client.get_world()
# 选择一个车辆蓝图
blueprint_library = world.get_blueprint_library()
vehicle_bp =
random.choice(blueprint_library.filter('vehicle.*'))
# 选择一个随机的生成点
spawn_point = random.choice(world.get_map().get_spawn_points())
# 生成车辆
vehicle = world.spawn_actor(vehicle_bp, spawn_point)
# 从agents库导入BehaviorAgent
from agents.navigation.behavior_agent import BehaviorAgent
# 创建BehaviorAgent
agent = BehaviorAgent(vehicle)
# 设置目的地(这里随机选择一个点作为示例)
destination =
random.choice(world.get_map().get_spawn_points()).location
agent.set_destination(agent.vehicle.get_location(),
destination, clean=True)
# 简单的控制循环
while True:
# 更新代理并获取控制信息
control = agent.run_step()
vehicle.apply_control(control)
# 检查是否到达目的地(这里简化检查,实际使用时需要更精确的方式)
if vehicle.get_location().distance(destination) < 10.0:
print("目的地已到达")
break
# 清理
print("清理车辆")
vehicle.destroy()

全 局 路 径 规 划
分析上面的代码,发现有关全局规划的代码只有一行
这行代码的作用是告诉BehaviorAgent代理:从当前控制的车辆所在位置开始,规划一条
到给定destination的路径,并确保在开始之前清除任何旧的路径或目标信息。这是自动
驾驶仿真中常见的步骤,用于初始化或更新车辆的行进目标。
这行代码位于~/carla_0.9.10.1/PythonAPI/carla/agents/navigation/behavior_agent.py中
在这段代码中:
获 取 起 始 和 终 点 的 路 点 :首先,代码将 start_location  和 end_location  转换成
CARLA 的路点(Waypoint)。这些路点是地图上的具体位置,全局路线规划器将用它们来
计算路径。
if __name__ == '__main__':
try:
main()
except KeyboardInterrupt:
pass
finally:
print('仿真结束!')
agent.set_destination(agent.vehicle.get_location(), destination,
clean=True)
def set_destination(self, start_location, end_location,
clean=False):
...
self.start_waypoint = self._map.get_waypoint(start_location)
self.end_waypoint = self._map.get_waypoint(end_location)
route_trace = self._trace_route(self.start_waypoint,
self.end_waypoint)
self._local_planner.set_global_plan(route_trace, clean)

使 用  _trace_route 方 法 计 算 路 径 :_trace_route  方法接受起始和结束路点作为输入,
并返回一系列的路点,代表从起始位置到目标位置的最优路径。它内部调用了全局路线规划
器(GlobalRoutePlanner)的 trace_route  方法来计算这个路径。
设 置 局 部 规 划 器 的 全 局 计 划 :最后,计算出的路径(路点序列)被传递给局部规划器
(LocalPlanner),它将使用这些路点来导航和执行驾驶决策。
_trace_route 方 法 方法是 set_destination  中用来与全局路线规划器交互的关键部分。它
确保了 BehaviorAgent  可以根据CARLA的道路网络来规划路径。下面是对这个方法的详细
分析:
self.start_waypoint = self._map.get_waypoint(start_location)
self.end_waypoint = self._map.get_waypoint(end_location)
route_trace = self._trace_route(self.start_waypoint,
self.end_waypoint)
self._local_planner.set_global_plan(route_trace, clean)
def _trace_route(self, start_waypoint, end_waypoint):
if self._grp is None:
wld = self.vehicle.get_world()
#这个类是全局路线规划器的数据访问对象(Data Access Object,DAO)。它
提供了访问和操作地图数据所需的接口和功能。在这里,它被初始化为 dao,并且接收了
CARLA世界的地图和采样分辨率(sampling_resolution)作为参数。
dao = GlobalRoutePlannerDAO(wld.get_map(),
sampling_resolution=self._sampling_resolution)
#这是全局路线规划器的主类。它使用前面创建的 dao 对象来访问地图数据,并提
供实际的路线规划功能。
grp = GlobalRoutePlanner(dao)
#这个方法调用是对全局路线规划器的初始化设置。在调用 setup 方法后,grp
就准备好进行路线规划了。
grp.setup()
self._grp = grp
#从起点到终点规划的路径
route = self._grp.trace_route(
start_waypoint.transform.location,
end_waypoint.transform.location)

初 始 化 全 局 路 线 规 划 器 :如果全局路线规划器 (_grp ) 尚未初始化,代码将创建一个新的
GlobalRoutePlanner  实例。这个实例使用地图数据和采样分辨率来设置道路网络。
setup()中的self.topology = self.dao.get_topology()用于提取地图拓扑结构,具体格式为:
entry (Waypoint1): 代表道路的入口点,是这段道路的开始。它是一个Waypoint
对象,包含了该点的详细信息,如坐标、车道信息等。
exit (Waypoint2): 代表道路的出口点,是这段道路的结束。它也是一个
Waypoint对象,包含了该点的详细信息。
path ([Waypoint1_1, Waypoint1_2, ......]): 表示从入口到出口的路径点list,间
距是由前面的sampling resolution决定的。每个元素都是一个Waypoint对象,表
示路径上的一个具体位置(lane中央)。这些路径点一起形成了从入口到出口的完
整道路。
return route
# inside the grp.setup()
#def setup(self):
#      """
#      Performs initial server data lookup for detailed topology
#      and builds graph representation of the world map.
#      """
#      self._topology = self._dao.get_topology()
#      self._graph, self._id_map, self._road_id_to_edge =
self._build_graph()
#      self._find_loose_ends()
#      self._lane_change_link()
[{entry:Waypoint1, exit:Waypoint2, path:[Waypoint1_1,
Waypoint1_2,......]},
{entry:Waypoint1, exit:Waypoint2, path:[Waypoint1_1,
Waypoint1_2,......]},
......]
# global_route_planner.py
self._graph, self._id_map, self._road_id_to_edge =
self._build_graph()

这行代码是在构建一个图结构,用来表示路网的拓扑结构。这个图结构是进行路径规划和导
航时的基础_build_graph()是一个方法,其目的是构建代表整个路网的图(Graph)。在
这个图中,节点可能代表路口或道路段的特定点,边代表道路连接这些点。返回的图通常是
一个有 向 图 ,它详细描述了如何从路网中的一个点移动到另一个点,包括道路的连接关
系、方向、长度等信息
计 算 路 径 :通过调用全局路线规划器的 trace_route  方法,计算从起始路点到结束路点的
最佳路径。这个方法返回的是一系列的(Waypoint, RoadOption)元组,表示整个路径。使
用 的 是 A *算 法
返 回 计 算 出 的 路 径 :将计算出的路径返回,以便 set_destination  方法可以进一步处
理。
通过这种方式,BehaviorAgent  能够计算出一条详细的路径,局部规划器随后会使用这条
路径来控制车辆行驶,同时考虑车辆的动态行为、交通规则和环境因素
局 部 路 径 规 划 器
全局路线规划好以后,agent会初始化局部路线规划器,方便后面的轨迹规划
具体的代码如下:
self._graph: 这是构建的图本身,包含了路网的所有节点和边。在路径规划中,算法会在
这个图上运行,以找到从起点到终点的最短路径或最优路径。
self._id_map: 这个映射表包含了图中节点的ID和它们在CARLA世界中对应的对象(如
Waypoint)。这允许规划器将图算法找到的路径转换为实际的路点,这些路点可以被用来导
航和控制车辆。以字典的形式展示,key是每一个entry/exit waypoint的坐标位置,
value是它们在graph里的id
self._road_id_to_edge: 这是一个从CARLA道路ID到图中边的映射。在CARLA中,每段
道路都有一个唯一的ID,这个映射允许将这些道路ID与图中的边相对应。这对于理解图中的边
如何对应于实际道路网络很有用。一个三层字典,最外层是carla里的道路id,中间一层是
carla里的在该道路上的section id, 最后一层是carla 里的lane id。Road包含
Section,Section包含Lane
# inside set_destination() function in behavior_agent.py
self._local_planner.set_global_plan(route_trace, clean)
def set_global_plan(self, current_plan):
"""
Resets the waypoint queue and buffer to match the new plan.
Also

waypoint_buffer里存的导航点是carla里短期跟随的路线,它每经过一个点就会把历史数据
扔掉,而这种操作用deque/queue数据类型效率最高(FIFO)。当waypoint_buffer里的点
都被扔出去变空之后,waypoints_queue就会再次弹出自己的五个点,送给
waypoint_buffer。如此循环,随着离目的地越来越近,waypoints_queue会被一点点pop,
最终到达目的地时全部清空。
主 循 环
sets the global_plan flag to avoid creating more waypoints
:param current_plan: list of (carla.Waypoint, RoadOption)
:return:
"""
# Reset the queue
self._waypoints_queue.clear()#清空当前的路径队列
for elem in current_plan:
self._waypoints_queue.append(elem)#将新的全局计划中的每个元
素(每个waypoint及其对应的road option)加入到这个队列中
self._target_road_option = RoadOption.LANEFOLLOW#默认情况下,
如果没有其他指示,车辆将继续沿着当前车道行驶
# and the buffer
self._waypoint_buffer.clear()#清空当前的waypoint缓冲区
for _ in range(self._buffer_size):#从更新后的路径队列中取出前
_buffer_size个元素填充到缓冲区中。这个缓冲区用于存储即将到来的waypoints,以便
局部规划器可以提前做出决策。
if self._waypoints_queue:
self._waypoint_buffer.append(
self._waypoints_queue.popleft())
else:
break
self._global_plan = True#表示已经加载了一个全局规划,局部规划器应该
遵循这个计划进行导航
while True:
clock.tick_busy_loop(60)#这个调用确保了程序以大约60帧每秒的速
度运行。这是确保仿真稳定和可预测的重要一步。
if controller.parse_events():#这个调用检查并处理输入事件(如
按键或者窗口关闭事件),如果返回True(表示发生了退出事件),循环就会结束。
return

# As soon as the server is ready continue!
if not world.world.wait_for_tick(10.0):#等待下一个仿真
tick,如果在指定时间内(这里是10.0秒)没有收到tick,就会继续循环。
continue
if args.agent == "Roaming" or args.agent == "Basic":
if controller.parse_events():
return
# as soon as the server is ready continue!
world.world.wait_for_tick(10.0)
world.tick(clock)#更新世界状态
world.render(display)#渲染世界到显示屏
pygame.display.flip()
control = agent.run_step()#更新BehaviorAgent的信息之
后,agent运行新的一步规划,并产生相应的控制命令。
control.manual_gear_shift = False
world.player.apply_control(control)#汽车执行产生的控制
命令,在仿真世界运行。
else:
agent.update_information(world)#BehaviorAgent更新汽车
的实时信息,方便更新行为规划
world.tick(clock)
world.render(display)
pygame.display.flip()
# Set new destination when target has been reached
if len(agent.get_local_planner().waypoints_queue) <
num_min_waypoints and args.loop:
agent.reroute(spawn_points)
tot_target_reached += 1
world.hud.notification("The target has been
reached " +
str(tot_target_reached)
+ " times.", seconds=4.0)
elif len(agent.get_local_planner().waypoints_queue)
== 0 and not args.loop:#结束循环条件:路径点队列为空并且没有设置循环队列

核心代码如下:
其中,agent.update_information(vehicle) ,更新的内容如下
print("Target reached, mission
accomplished...")
break
speed_limit = world.player.get_speed_limit()
agent.get_local_planner().set_speed(speed_limit)
control = agent.run_step()
world.player.apply_control(control)
while True:
world.tick()
agent.update_information(vehicle)
control = agent.run_step(debug=True)
vehicle.apply_control(control)
# behavior_agent.py update_information function
self.speed = get_speed(self.vehicle)#更新汽车的速度信息
self.speed_limit = world.player.get_speed_limit#找到汽车的速度上限
self._local_planner.set_speed(self.speed_limit)#设置轨迹规划的目标速度
self.direction = self._local_planner.target_road_option#是
waypoint_buffer里面最近的一个waypoint的road_option,告诉用户是否涉及变道
self.look_ahead_steps = int((self.speed_limit) / 10)#如果速度是30,
这里就是3
self.incoming_waypoint, self.incoming_direction =
self._local_planner.waypoints_queue[look_ahead_steps]#取出前三个点,看
是哦都到达了交叉口,如果没有,就接着保持车道
if self.incoming_direction is None:
self.incoming_direction = RoadOption.LANEFOLLOW

行为规划:1)正常驾驶的行为规划;2)针对交通信号灯的行为规划;3)针对行人的行
为规划;4)针对路上其它车辆的行为规划;5)交叉口的行为规划
正 常 驾 驶 的 行 为 规 划 :主要是针对纵向的速度规划
具体实现:
self.is_at_traffic_light = world.player.is_at_traffic_light()
if self.ignore_traffic_light:
self.light_state = "Green"
else:
# This method also includes stop signs and intersections.
self.light_state =
str(self.vehicle.get_traffic_light_state())#server直接读取ego vehicle
是否处于交通信号灯附近
control = agent.run_step(debug=True)
vehicle.apply_control(control)
control = self._local_planner.run_step(
target_speed= min(self.behavior.max_speed,
self.speed_limit - self.behavior.speed_lim_dist), debug=debug)
# inside local_planner_behavior.py run_step()
def run_step(self, target_speed=None, debug=False):
if target_speed is not None:
self._target_speed = target_speed
else:
self._target_speed = self._vehicle.get_speed_limit()
if len(self.waypoints_queue) == 0:
control = carla.VehicleControl()
control.steer = 0.0
control.throttle = 0.0
control.brake = 1.0
control.hand_brake = False
control.manual_gear_shift = False
return control

之前说过的全局规划会生成两个长度不同的队列,一个用于装全局路径,一个用于装几个
点。当全局路径长度为0了说明到达了终端,将车辆的转角置为0,油门置为0,刹车置为
1。如果还没有到目的地,就看一下短期的队列是否还有目标点,如果没有了重新添加。
首先从地图中获得当前的路点,接着从短期的buffer中获取最近的点作为目标点,根据速度
不同,选取不同的pid参数,通过pid控制器来计算出油门刹车和转角
# Buffering the waypoints
if not self._waypoint_buffer:
for i in range(self._buffer_size):
if self.waypoints_queue:
self._waypoint_buffer.append(
self.waypoints_queue.popleft())
else:
break
# Current vehicle waypoint
self._current_waypoint =
self._map.get_waypoint(self._vehicle.get_location())
# Target waypoint
self.target_waypoint, self.target_road_option =
self._waypoint_buffer[0]
if target_speed > 50:
args_lat = self.args_lat_hw_dict
args_long = self.args_long_hw_dict
else:
args_lat = self.args_lat_city_dict
args_long = self.args_long_city_dict
self._pid_controller = VehiclePIDController(self._vehicle,
args_lateral=args_lat,
args_longitudinal=args_long)
control = self._pid_controller.run_step(self._target_speed,
self.target_waypoint)

接着我们将根据自身的位置和waypoint_buffer里现存的目标点位置做对比,凡是距离离当
前位置太近的目标点,都一律被剔除,这样就保证了汽车不会走回头路。
面 向 交 通 信 号 灯 的 行 为 规 划
如果车辆在交叉口,并且信号为红灯的话,而且车辆本身没有设置忽略红灯,就停下来。具
体实现如下:
# Purge the queue of obsolete waypoints
vehicle_transform = self._vehicle.get_transform()#获取车辆当
前的位置和方向
max_index = -1#用于记录在路径点缓冲区中,所有需要被移除的路径点的最大
索引值。
for i, (waypoint, _) in enumerate(self._waypoint_buffer):
if distance_vehicle(
waypoint, vehicle_transform) <
self._min_distance:
max_index = i#如果车辆与路径点的距离小于某个最小距离
self._min_distance,这意味着车辆已经接近或经过了这个路径点,因此更新max_index
为当前路径点的索引。
if max_index >= 0:
for i in range(max_index + 1):#如果max_index大于或等于0,
说明至少有一个过时的路径点需要从缓冲区中移除。
self._waypoint_buffer.popleft()
if debug:#如果启用了调试模式(debug为True),则调用draw_waypoints
函数绘制目标路径点。
draw_waypoints(self._vehicle.get_world(),
[self.target_waypoint], 1.0)
return control
if self.traffic_light_manager(ego_vehicle_wp) != 0:
return self.emergency_stop()
def traffic_light_manager(self, waypoint):
"""
This method is in charge of behaviors for red lights and
stops.
WARNING: What follows is a proxy to avoid having a car
brake after running a yellow light.

面 向 行 人 的 行 为 规 划
检测自己未来的行驶路径上是否有行人,如果有行人且距离小于一定的阈值,那么它会立刻
做一个急刹。
This happens because the car is still under the influence
of the semaphore,
even after passing it. So, the semaphore id is temporarely
saved to
ignore it and go around this issue, until the car is near a
new one.
:param waypoint: current waypoint of the agent
"""
light_id = self.vehicle.get_traffic_light().id if
self.vehicle.get_traffic_light() is not None else -1
if self.light_state == "Red":
if not waypoint.is_junction and
(self.light_id_to_ignore != light_id or light_id == -1):
return 1
elif waypoint.is_junction and light_id != -1:
self.light_id_to_ignore = light_id
if self.light_id_to_ignore != light_id:
self.light_id_to_ignore = -1
return 0

pedestrian_avoid_manager()函数的实现:
重点是_bh_is_vehicle_hazard函数用来检测给定列表中的行人(或其他类型的障碍物)是
否对车辆构成威胁。它是基于车辆当前的位置、方向和行人的位置进行计算。
#检测当前车辆周围是否有行人以及行人的状态。它返回三个值:walker_state: 一个布尔
值,表示是否检测到行人;walker: 检测到的行人对象;w_distance: 行人与车辆中心之间
的距离
walker_state, walker, w_distance = self.pedestrian_avoid_manager(
ego_vehicle_loc, ego_vehicle_wp)
if walker_state:
# Distance is computed from the center of the two cars,
# we use bounding boxes to calculate the actual distance
distance = w_distance - max(
walker.bounding_box.extent.y, walker.bounding_box.extent.x)
- max(
self.vehicle.bounding_box.extent.y,
self.vehicle.bounding_box.extent.x)
# Emergency brake if the car is very close.
if distance < self.behavior.braking_distance:
return self.emergency_stop()
walker_list =
self._world.get_actors().filter("*walker.pedestrian*")#获取当前世界中
所有行人的列表
def dist(w):
return w.get_location().distance(waypoint.transform.location)#
行人与车辆路径的直线距离
walker_list = [w for w in walker_list if dist(w) < 10]#筛选出所有与当
前车辆路径点距离小于10米的行人
#waypoint和location: 车辆的当前路径点和位置。walker_list: 需要检测的行人列
表;它取自行为定义的最小接近阈值和基于速度限制计算的值之间的较大者
#up_angle_th和low_angle_th: 这两个参数可能定义了用于检测前方危险的视角范围
#lane_offset: 指示在检测行人时是否考虑车道偏移。在这里,-1意味着检查当前车道左
侧的情况。
walker_state, walker, distance =
self._bh_is_vehicle_hazard(waypoint, location, walker_list, max(
self.behavior.min_proximity_threshold, self.speed_limit / 2),
up_angle_th=90, low_angle_th=0, lane_offset=-1)

面 向 其 他 车 辆 的 行 为 规 划
与行人的规划类似,不同的是,当ego vehicle检测到有车辆处于自己的驾驶路线上时,它可
以做的选择不再是仅仅刹车,还可以选择超车、跟车。
超 车
满足超车的条件:1.处于车道保持状态且前方有障碍车2.不在交叉口且ego车辆速度超
过10;3.超车数量为0且速度大于前方车辆,具体实现如下
vehicle_list = self._world.get_actors().filter("*vehicle*")
def dist(v):
return v.get_location().distance(waypoint.transform.location)
vehicle_list = [v for v in vehicle_list if dist(v) < 45 and v.id !=
self.vehicle.id]
vehicle_state, vehicle, distance = self._bh_is_vehicle_hazard(
waypoint, location, vehicle_list, max(
self.behavior.min_proximity_threshold,
self.speed_limit / 2), up_angle_th=180, lane_offset=-1)
if vehicle_state and self.direction == RoadOption.LANEFOLLOW and \
not waypoint.is_junction and self.speed > 10 \
and self.behavior.overtake_counter == 0 and self.speed >
get_speed(vehicle):
self._overtake(location, waypoint, vehicle_list)
def _overtake(self, location, waypoint, vehicle_list):
"""
This method is in charge of overtaking behaviors.
:param location: current location of the agent
:param waypoint: current waypoint of the agent
:param vehicle_list: list of all the nearby vehicles
"""
left_turn = waypoint.left_lane_marking.lane_change#当前路径点
左侧车道变更规则
right_turn = waypoint.right_lane_marking.lane_change#当前路径
点右侧车道变更规则

跟 车
left_wpt = waypoint.get_left_lane()#获取左车道上对应车辆位置的路
点
right_wpt = waypoint.get_right_lane()
#优先从左边变道
if (left_turn == carla.LaneChange.Left or left_turn ==  #
当前车道允许向左变道且与左车道与当前车道同向且可行驶
carla.LaneChange.Both) and waypoint.lane_id *
left_wpt.lane_id > 0 and left_wpt.lane_type ==
carla.LaneType.Driving:
new_vehicle_state, _, _ =
self._bh_is_vehicle_hazard(waypoint, location, vehicle_list, max(
self.behavior.min_proximity_threshold,
self.speed_limit / 3), up_angle_th=180, lane_offset=-1)
if not new_vehicle_state:#如果左侧车道安全
print("Overtaking to the left!")
self.behavior.overtake_counter = 200#超车计数器
self.set_destination(left_wpt.transform.location,
self.end_waypoint.transform.location, clean=True)
elif right_turn == carla.LaneChange.Right and
waypoint.lane_id * right_wpt.lane_id > 0 and right_wpt.lane_type ==
carla.LaneType.Driving:
new_vehicle_state, _, _ =
self._bh_is_vehicle_hazard(waypoint, location, vehicle_list, max(
self.behavior.min_proximity_threshold,
self.speed_limit / 3), up_angle_th=180, lane_offset=1)
if not new_vehicle_state:
print("Overtaking to the right!")
self.behavior.overtake_counter = 200
self.set_destination(right_wpt.transform.location,
self.end_waypoint.transform.location, clean=True)
# Emergency brake if the car is very close.
if distance < self.behavior.braking_distance:
return self.emergency_stop()
else:
control = self.car_following_manager(vehicle, distance)

当车辆不满足超车且障碍物距离未到刹车的时候,进入跟车模式,跟车模式核心是和前方车
辆保持固定的距离,通过调整速度实现
def car_following_manager(self, vehicle, distance, debug=False):
"""
Module in charge of car-following behaviors when there's
someone in front of us.
:param vehicle: car to follow
:param distance: distance from vehicle
:param debug: boolean for debugging
:return control: carla.VehicleControl
"""
vehicle_speed = get_speed(vehicle)#获取前方车辆的速度。
delta_v = max(1, (self.speed - vehicle_speed) / 3.6)#计算自车
与前车的速度差。此处速度从m/s转换为km/h,因此除以3.6。
ttc = distance / delta_v if delta_v != 0 else distance /
np.nextafter(0., 1.)#ttc (Time to Collision): 计算与前车的碰撞时间。这是
一个常用的距离和速度安全性指标。
# Under safety time distance, slow down.
if self.behavior.safety_time > ttc > 0.0:#如果TTC小于安全时间
(self.behavior.safety_time),则说明跟车距离太近,需要减速。target_speed
设置为前车速度减去一定值(self.behavior.speed_decrease),同时考虑不超过最大
速度和速度限制。
control = self._local_planner.run_step(
target_speed=min(positive(vehicle_speed -
self.behavior.speed_decrease),
min(self.behavior.max_speed,
self.speed_limit - self.behavior.speed_lim_dist)),
debug=debug)
# Actual safety distance area, try to follow the speed of
the vehicle in front.
elif 2 * self.behavior.safety_time > ttc >=
self.behavior.safety_time:#判断是否在双倍安全时间距离内,但超过安全时间,这种
情况下会尝试匹配前车速度。
control = self._local_planner.run_step(
target_speed=min(max(self.min_speed,
vehicle_speed),
min(self.behavior.max_speed,
self.speed_limit - self.behavior.speed_lim_dist)),
debug=debug)

TOWN 描 述
town01 具有所有“ T型交叉路口”的基本城镇布局。
town02 与Town01类似,但更小一些
town03 最复杂的城镇,有一个5车道的交叉路口,一个环形路口,不平坦的路面,一个
隧道等等。
town04 高速公路与小镇的循环
town05 方形网格城镇,有十字路口和一座桥。每个方向都有多条车道。用于测试车辆变
道算法。
town06 有许多出入口的高速公路。
town07 乡村环境,道路狭窄,几乎没有红绿灯
town10 一个带有不同环境的城市环境,例如林荫大道,纹理更加逼真。
地图导入
导入自己制作的opendrive格式的地图
# Normal behavior.
else:
control = self._local_planner.run_step(
target_speed=min(self.behavior.max_speed,
self.speed_limit - self.behavior.speed_lim_dist), debug=debug)
return control
cd ~/carla/Import
./ImportAssets.sh
#coding=utf-8
import carla
import io
def main():
# 连接到CARLA服务器
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
# 加载自定义地图

Carla知识点
基 本 概 念
Carla是一款开 源 的自 动 驾 驶 仿真器,它基本可以用来帮助训练自动驾驶的所有模块,包括
感知系统,Localization, 规划系统等等
xodr_path =
str('/home/wj/carla_0.9.10.1/PythonAPI/util/opendrive/TownBig.xodr'
)
with io.open(xodr_path,'r', encoding='utf-8') as od_file:
data = od_file.read()
data = data.encode('utf-8')
vertex_distance = 1.0  # in meters
max_road_length = 500.0  # in meters
wall_height = 0.5      # in meters
extra_width = 1.0      # in meters
world = client.generate_opendrive_world(
data, carla.OpendriveGenerationParameters(
vertex_distance=vertex_distance,
max_road_length=max_road_length,
wall_height=wall_height,
additional_width=extra_width,
smooth_junctions=True,
enable_mesh_visibility=True))
print("the current world is:", world)
# 接下来可以启动仿真,添加车辆和传感器等
if __name__ == '__main__':
main()

架 构
Carla主要分为Server与Client两个模块,Server端用来建立这个仿真世界,而Client端则是
由用户控制,用来调整、变化这个仿真世界。
Server: Server端负责任何与仿真本身相关的事情:从3D渲染汽车、街道、建筑,传感器模
型的构建,到物理计算等等。它就像一个造 物 主 ,  将整个世界建造出来,并且根据Client
的外来指令更新这个世界。它本身是基于UnrealEnigne做出的3D渲染。
Client:  如果server构造了整个世界,那么这个世界不同时刻到底该如何运转(比如天气是
什么样,有多少辆车在跑,速度是多少)则是由Client端控制的。用户通过书写Python脚本
(最新版本C++  也可以)来向Server端输送指令指导世界的变化,Server根据用户的指令去
执行。(可以理解为Client端耍耍嘴皮子下个指令,咱们的造物主亲力亲为去执行这些指
令。) 另外,Client端也可以接受Server端的信息,譬如某个照相机拍到的路面图片。
核 心 模 块
Traffic Manager: 模拟类似现实世界负责的交通环境。通过这个模块,用户可以定义N多不
同车型、不同行为模式、不同速度的车辆在路上与Ego-Vehicle交互
Sensors: Carla里面有各种各样模拟真实世界的传感器模型,包括相机、激光雷达、声波雷
达、IMU、GNSS等等。为了让仿真更接近真实世界,它里面的相机拍出的照片甚至还有畸
变和动态模糊效果。用户一般将这些Sensor attach到不同的车辆上来收集各种数据。
Recorder:  用来记录仿真每一个时刻(Step)的状态,可以用来回顾、复现等等。
ROS bridge:  这个模块可以让Carla与ROS还有Autoware交互,正是这个模块的存在使得
在仿真里测试你的自动驾驶系统变得可能。
Open Assest:这个模块可以允许你为仿真世界添加customized的物体库

<!-- course-full-migration:autodrive:Carla-Autoware联合仿真实战-b3073434 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240301-Carla-Autoware联合仿真实战 · 第三章

第三章
ROS与 CARLA_ROS_BRIDGE 实操讲解
主  讲:       少 铭
公众号:自动驾驶之心
Carla-Autoware联合仿真课程

公众号
B站
知识星球
视频号

主要内容
1 ROS系统安装与配置
2 创建工作空间
3 ROS通信编程
4 ROS中的关键组件
5 CARLA_ROS_BRIDGE的部署
6 二次开发:在CARLA中部署自己的自动驾驶算法

ROS系统安装与配置01

ROS系统--三个层次
www.zdjszx.com

ROS系统--计算图
www.zdjszx.com
计算图(Computation Graph)是一个由ROS进程组成的点对点网络,它们能够共同处理数据。ROS的基本计算图概
念有节点(Nodes)、主节点(Master)、参数服务器(Parameter Server)、消息(Messages)、服务(Services)、
话题(Topics)和袋(Bags),它们都以不同的方式向图(Graph)提供数据。

ROS系统--计算图
www.zdjszx.com

ROS系统--话题与服务的区别
www.zdjszx.com

ROS系统--话题与服务的区别
www.zdjszx.com

ROS系统--话题与服务的区别
www.zdjszx.com

ROS系统--文件系统
www.zdjszx.com

ROS系统--开源社区
www.zdjszx.com

ROS系统--三个层次
www.zdjszx.com

ROS安装与配置--安装方法
www.zdjszx.com
wget http://fishros.com/install -O fishros && . fishros#鱼香ROS
XXXXXX
XXXXXX

ROS安装与配置--安装完成
www.zdjszx.com
使用roscore命令启动ROS Master

ROS安装与配置--命令工具
www.zdjszx.com

ROS初次实践--第一个ROS例程(小海龟仿真)
www.zdjszx.com

ROS初次实践--第一个ROS例程(小海龟仿真)
www.zdjszx.com
使用rqt_graph可视化工具查看系统中运行的计算图

ROS初次实践--第一个ROS例程(小海龟仿真)
www.zdjszx.com

创建工作空间02

什么是工作空间
www.zdjszx.com

创建工作空间
www.zdjszx.com

创建功能包
www.zdjszx.com

ROS工作空间的覆盖
www.zdjszx.com

ROS通信编程03

ROS通信编程
www.zdjszx.com

ROS通信编程--发布者
www.zdjszx.com

ROS通信编程--订阅者
www.zdjszx.com

ROS通信编程--编译
www.zdjszx.com

ROS通信编程--运行
www.zdjszx.com

ROS通信编程--消息自定义
www.zdjszx.com

ROS通信编程
www.zdjszx.com

ROS互联--分布式编程
www.zdjszx.com
无人驾驶汽车硬件组成

ROS互联--分布式编程
www.zdjszx.com

ROS互联--分布式编程
www.zdjszx.com

ROS互联--分布式编程
www.zdjszx.com

ROS中的关键组件04

ROS中的关键组件
自动驾驶之心
www.zdjszx.com
ü           launch文件
p           TF坐标转换
p           QT工具箱
p           Rviz可视化平台

ROS中的关键组件--Launch文件
www.zdjszx.com

ROS中的关键组件--Launch文件
www.zdjszx.com

ROS中的关键组件--Launch文件
www.zdjszx.com

ROS中的关键组件--Launch文件
www.zdjszx.com

ROS中的关键组件
自动驾驶之心
www.zdjszx.com
ü           launch文件
ü           TF坐标转换
p           QT工具箱
p           Rviz可视化平台

ROS中的关键组件--TF坐标变化
www.zdjszx.com

ROS中的关键组件--TF坐标变化
www.zdjszx.com

ROS中的关键组件--TF坐标变化
www.zdjszx.com

ROS中的关键组件--TF坐标变化
www.zdjszx.com

ROS中的关键组件--TF坐标变化
www.zdjszx.com

ROS中的关键组件--TF坐标变化
www.zdjszx.com

ROS中的关键组件--TF坐标变化
www.zdjszx.com

ROS中的关键组件--TF坐标变化
www.zdjszx.com

ROS中的关键组件
自动驾驶之心
www.zdjszx.com
ü           launch文件
ü           TF坐标转换
ü           QT工具箱
p           Rviz可视化平台

ROS中的关键组件--Qt工具箱
www.zdjszx.com

ROS中的关键组件--Qt工具箱
www.zdjszx.com

ROS中的关键组件--Qt工具箱
www.zdjszx.com

ROS中的关键组件--Qt工具箱
www.zdjszx.com
Topic监听工具--Topic Monitor

ROS中的关键组件--Qt工具箱
www.zdjszx.com
数据包的记录与回放--Bag

ROS中的关键组件
自动驾驶之心
www.zdjszx.com
ü           launch文件
ü           TF坐标转换
ü           QT工具箱
ü           Rviz可视化平台

ROS中的关键组件--Rviz可视化平台
www.zdjszx.com

ROS中的关键组件--Rviz可视化平台
www.zdjszx.com

ROS中的关键组件--Rviz可视化平台
www.zdjszx.com

ROS中的关键组件--Rviz可视化平台
www.zdjszx.com

ROS中的关键组件--Rviz可视化平台
www.zdjszx.com

Carla_ros_bridge的部署05

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
p Demo运行
p 常见话题
p 传感器参数配置及修改
p 多个智能体的生成
p Carla-ros-bridge的整体架构
p 数据流的梳理及分析
p Carla-ros-bridge的二次开发--布局修改
p Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--源码安装
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--源码安装
自动驾驶之心
www.zdjszx.com
编译成功的界面 Carla-ros-bridge的功能包

Carla_ros_bridge的部署--源码安装
自动驾驶之心
www.zdjszx.com
• 提供传感器数据(激光雷达、语义激光雷达、相机(深
度、分割、rgb、dvs)、全球导航卫星系统、雷达、
IMU)
• 提供对象数据(转换(通过[tf](http://wiki.ros.org/tf)),
红绿灯状态,可视化标记,碰撞,车道入侵)
• 控制AD代理(转向/油门/制动器)
• 控制CARLA(支持同步模式、播放/暂停模拟、设置模拟
参数)
功能
Carla-ros-bridge的功能包

Carla_ros_bridge的部署--功能包
自动驾驶之心
www.zdjszx.com
附带的功能包

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
p 常见话题
p 传感器参数配置及修改
p 多个智能体的生成
p Carla-ros-bridge的整体架构
p 数据流的梳理及分析
p Carla-ros-bridge的二次开发--布局修改
p Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--运行Demo
自动驾驶之心
www.zdjszx.com
carla_ros_bridge 功能包是运行基本 ROS 桥接 功能所需的主要功能包。这个包封装了操作 Carla 服务端的 API,使用户
不用关心 Server 层的东西,直接通过其提供的几个ROS service 创建车辆、传感器、路灯等等各种 objects ,并对其进
行了管理,同时将各类传感器数据从 Carla 格式转化为 ROS 消息 publish 出去。

Carla_ros_bridge的部署--运行Demo
自动驾驶之心
www.zdjszx.com
launch运行界面
carla ros manual control界面

Carla_ros_bridge的部署--运行Demo
自动驾驶之心
www.zdjszx.com
Node Graph与Topic Monitor rviz

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
ü 常见话题
p 传感器参数配置及修改
p 多个智能体的生成
p Carla-ros-bridge的整体架构
p 数据流的梳理及分析
p Carla-ros-bridge的二次开发--布局修改
p Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--常见话题
自动驾驶之心
www.zdjszx.com
Ø 配置参数修改位于: carla_ros_bridge/config/settings.yaml
Ø 多智能体生成

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
ü 常见话题
ü 传感器参数配置及修改
p 多个智能体的生成
p Carla-ros-bridge的整体架构
p 数据流的梳理及分析
p Carla-ros-bridge的二次开发--布局修改
p Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--传感器sensors部署
自动驾驶之心
www.zdjszx.com
Ø 修改sensors.json文件改变传感器配置
修改了view相机的大小及视角

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
ü 常见话题
ü 传感器参数配置及修改
ü 多个智能体的生成
p Carla-ros-bridge的整体架构
p 数据流的梳理及分析
p Carla-ros-bridge的二次开发--布局修改
p Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--多个智能体生成
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--多个智能体生成
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
ü 常见话题
ü 传感器参数配置及修改
ü 多个智能体的生成
ü Carla-ros-bridge的整体架构
p 数据流的梳理及分析
p Carla-ros-bridge的二次开发--布局修改
p Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--整体架构
自动驾驶之心
www.zdjszx.com
Carla_ros_bridge
carla_ros_bridge_with_example_ego_vehicle.launch
carla_ros_bridge.launch
Carla_ego_vehicle carla_example_ego_vehicle.launch
Carla_manual_control carla_manual_control.launch

Carla_ros_bridge的部署--整体架构
自动驾驶之心
www.zdjszx.com
Carla_ros_bridge carla_ros_bridge.launch
除了加载配置参数文件config/settings.yaml还会触发
bridge.py,主要包括CarlaRosBridge 类:
• 该类是脚本的核心,用于管理CARLA和ROS之间的通
信。
• 构造函数接收CARLA世界对象和参数字典,初始化各
种设置和发布者。
• 包含多个方法来处理车辆、传感器、演员(actors)
等的创建和更新。
• 支持异步和同步模式,通过线程处理CARLA世界的更
新。
• 处理天气变化和ROS时钟的更新。

Carla_ros_bridge的部署--整体架构
自动驾驶之心
www.zdjszx.com
加 载 配 置 参 数 文 件 c o n f i g / s e n s o r s . j s o n 还 会 触 发
carla_ego_vehicle.py,主要包括CarlaEgoVehicle 类:
• 该类是脚本的核心,用于管理生成ego_vehicle和其对
应的传感器。
• 初始化生成AD车的位置,设置蓝图等。
• 代码/配置文件修改传感器参数。
Carla_ego_vehicle carla_example_ego_vehicle.launch

Carla_ros_bridge的部署--整体架构
自动驾驶之心
www.zdjszx.com
加载功能包carla_manual_control.py脚本,有World、
KeyboardControl、HUD、FadingText、HelpText五个类:
• World,处理渲染工作,监听世界。
• KeyboardControl,管理键盘输入的事件。
• HUD,处理信息显示。
• FadingText,是用来处理和现实HUD中逐渐淡出的文
本信息的,例如速度超限警告,压线警告等
• HelpText,展示帮助信息。
Carla_manual_control carla_manual_control.launch

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
ü 常见话题
ü 传感器参数配置及修改
ü 多个智能体的生成
ü Carla-ros-bridge的整体架构
ü 数据流的梳理及分析
p Carla-ros-bridge的二次开发--布局修改
p Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--数据流及分析
自动驾驶之心
www.zdjszx.com
Carla仿真世界
感知系统
传感器原始数据
决策规划系统
控制系统
底层执行器
Carla仿真世界
RGB Camera
Lidar
Gnss
Imu
vehicle_status
vehicle_info
Ø Carla原始数据的发布
(以bridge.py为例)
Ø 感知系统接收处理原始数据
(以实战项目为例)
Gnss回调
vehicle_status回调
point_cloud回调
Ø Carla中ego_vehicle执行发布轨迹
控制(以实战项目为例)
控制执行
(油门、制动、转角)

Carla_ros_bridge的部署--数据流及分析--Camera
自动驾驶之心
www.zdjszx.com
Ø Carla原始数据的发布(以bridge.py为例)
RGB Camera

Carla_ros_bridge的部署--数据流及分析--Camera
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--数据流及分析--Camera
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--数据流及分析--Lidar
自动驾驶之心
www.zdjszx.com
Ø Carla原始数据的发布(以bridge.py为例)
Lidar

Carla_ros_bridge的部署--数据流及分析--Lidar
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--数据流及分析--Gnss
自动驾驶之心
www.zdjszx.com
Ø Carla原始数据的发布(以bridge.py为例)
Gnss

Carla_ros_bridge的部署--数据流及分析--Gnss
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--数据流及分析--Imu
自动驾驶之心
www.zdjszx.com
Ø Carla原始数据的发布(以bridge.py为例)
Imu

Carla_ros_bridge的部署--数据流及分析--Imu
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--数据流及分析--vehicle_status/info
自动驾驶之心
www.zdjszx.com
Ø Carla原始数据的发布(以bridge.py为例)
vehicle_status/info

Carla_ros_bridge的部署--数据流及分析--vehicle_status/info
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
ü 常见话题
ü 传感器参数配置及修改
ü 多个智能体的生成
ü Carla-ros-bridge的整体架构
ü 数据流的梳理及分析
ü Carla-ros-bridge的二次开发--布局修改
p Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
• 速度曲线和碰撞曲线修改(修改carla_manual_control.py)
• 添加摄像头(修改sensor.json)
• Tab键切换视角(修改carla_manual_control.py、arla_ego_vehicle.py)

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
Ø 速度曲线和碰撞曲线修改(修改carla_manual_control.py)
1、添加关于碰撞的历史记录以及订阅actor_list和车辆速度的历史记录
2、订阅/carla/actor_list,触发函数self.carla_list_updated
3、车辆速度状态显示

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
Ø 速度曲线和碰撞曲线修改(修改carla_manual_control.py)
4、在碰撞函数中,添加碰撞参数的显示
5、添加碰撞事件的显示
6、在函数update_info_text中添加关于碰撞事件和速度的
动态显示

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
Ø 速度曲线和碰撞曲线修改(修改carla_manual_control.py)
7、修改界面布局
8、微调控件
9、控制类的构造函数中添加关于客户端和世界的建
立,用于调用actor的api

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
import carla
from carla_msgs.msg import CarlaActorList
from pygame.locals import K_TAB
import collections

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
ü 常见话题
ü 传感器参数配置及修改
ü 多个智能体的生成
ü Carla-ros-bridge的整体架构
ü 数据流的梳理及分析
ü Carla-ros-bridge的二次开发--布局修改
ü Carla-ros-bridge的二次开发--添加传感器修改
p Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
Ø 添加摄像头(修改sensor.json)

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
Ø Tab键切换视角(修改carla_manual_control.py、carla_ego_vehicle.py)
1、在carla_manual_control.py中KeyboardControl中init增加topic
2、TAB事件触发,发布topic
3、更改pygame显示窗口大小

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
4、在World类__init__中添加另一个界面显示初始化及订阅相应
的图像信息
5、调用self.on_view_image_front函数,这个是对图
像进行数据格式的转换并显示在pygame上的操作;
渲染函数render,增加另一个视角

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
Ø Tab键切换视角(修改carla_manual_control.py、carla_ego_vehicle.py)
1、加Bool类型的消息    from std_msgs.msg import Bool
2、在CarlaEgoVehicle类初_init_中订阅topic /carla_zsm/car_view
3、编写触发的Callback函数car_view_change_override

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
4、初始生成用sensors_simple1

Carla_ros_bridge的部署
自动驾驶之心
www.zdjszx.com
ü 源码安装与配置
ü Demo运行
ü 常见话题
ü 传感器参数配置及修改
ü 多个智能体的生成
ü Carla-ros-bridge的整体架构
ü 数据流的梳理及分析
ü Carla-ros-bridge的二次开发--布局修改
ü Carla-ros-bridge的二次开发--添加传感器修改
ü Carla-ros-bridge的二次开发--位姿的修改

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
Ø 关于生成车辆的位置蓝图、位置、姿态代码的更改(修改carla_ego_vehicle.py)
在CarlaEgoVehicle类中restart函数中

Carla_ros_bridge的部署--二次开发
自动驾驶之心
www.zdjszx.com
Ø 关于生成车辆的位置蓝图

实战项目讲解:在Carla中
部署自己的自动驾驶算法06

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com
项目计算图

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com
Carla仿真世界
感知系统
传感器原始数据
决策规划系统
控制系统
底层执行器
Carla仿真世界
RGB Camera
Lidar
Gnss
Imu
vehicle_status
vehicle_info
Ø Carla原始数据的发布
(以bridge.py为例)
Ø 感知系统接收处理原始数据
(以实战项目为例)
Gnss回调
vehicle_status回调
point_cloud回调
Ø Carla中ego_vehicle执行发布轨迹
控制(以实战项目为例)
控制执行
(油门、制动、转角)

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com
Ø 感知系统接收处理原始数据
Gnss回调

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com
Ø 感知系统接收处理原始数据
vehicle_status回调

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com
Ø 感知系统接收处理原始数据
point_cloud回调

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com
Ø 感知系统接收处理原始数据
point_cloud回调

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com
Ø Carla中ego_vehicle执行发布轨迹控制 控制执行 (油门、制动、转角)

Carla_ros_bridge的部署--项目讲解
自动驾驶之心
www.zdjszx.com
Carla仿真世界
感知系统
传感器原始数据
决策规划系统
控制系统
底层执行器
Carla仿真世界
RGB Camera
Lidar
Gnss
Imu
vehicle_status
vehicle_info
Ø Carla原始数据的发布
(以bridge.py为例)
Ø 感知系统接收处理原始数据
(以实战项目为例)
Gnss回调
vehicle_status回调
point_cloud回调
Ø Carla中ego_vehicle执行发布轨迹
控制(以实战项目为例)
控制执行
(油门、制动、转角)

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
125

<!-- course-full-migration:autodrive:Carla-Autoware联合仿真实战-5a3052fb -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20240301-Carla-Autoware联合仿真实战 · 第六章

/vector_map_center_lines_rviz
/waypoints_velocity
在UE中搭建显示世界的孪生场景
编 译 版 Carla安 装 与 配 置
安装
官网链接 https://carla.readthedocs.io/en/latest/start_quickstart/
建议200G的空间,6G以上GPU
端口设置
安装基础依赖:
iptables -I INPUT -p tcp --dport 2000 -j ACCEPT
iptables -I INPUT -p tcp --dport 2001 -j ACCEPT
iptables-save
sudo apt-get update &&
sudo apt-get install wget software-properties-common &&
sudo add-apt-repository ppa:ubuntu-toolchain-r/test &&
wget -O - https://apt.llvm.org/llvm-snapshot.gpg.key|sudo apt-key
add - &&
sudo apt-add-repository "deb http://apt.llvm.org/xenial/ llvm-
toolchain-xenial-8 main" &&
sudo apt-get update
sudo apt-get install aria2
sudo apt-get install vulkan-utils
sudo apt-get install libvulkan1 mesa-vulkan-drivers vulkan-utils

登录https://store.epicgames.com/zh-CN/,注册unreal engine账号,并于github账号关联
sudo apt-get install build-essential clang-8 lld-8 g++-7 cmake
ninja-build libvulkan1 python python-pip python-dev python3-dev
python3-pip libpng-dev libtiff5-dev libjpeg-dev tzdata sed curl
unzip autoconf libtool rsync libxml2-dev &&
pip2 install --user setuptools &&
python2 -m pip install pygame &&
python2 -m pip install numpy &&
pip3 install --user -Iv setuptools==47.3.1 &&
pip2 install --user distro &&
pip3 install --user distro
sudo update-alternatives --install /usr/bin/clang++ clang++
/usr/lib/llvm-8/bin/clang++ 180 &&
sudo update-alternatives --install /usr/bin/clang clang
/usr/lib/llvm-8/bin/clang 180

然后进入个人中心

这里因为我已经把两个库连接上了,所以显示以连接,操作过程比较简单,跟着流程走就
行。然后进入自己的github,就能看到这个私有库了
没有的话,fork以下就可以,这里也推荐用windows直接download,或者迅雷,然后拷过来
解压
安 装 Unreal Engine4.24
git clone --depth=1 -b 4.24
https://github.com/EpicGames/UnrealEngine.git ~/UnrealEngine-4.24

安 装 carla
执行安装
添加环境变量到~/.bashrc
carla下载好后,会在根目录出现carla文件夹,./Update.sh完成后,会在/home/
(username)/carla/Unreal/CarlaUE4文件夹下出现content文件夹
cd ~/UnrealEngine-4.24
#这里需要下在一个文本格式的文件
wget https://carla-releases.s3.eu-west-
3.amazonaws.com/Linux/UE_Patch/430667-13636743-patch.txt 430667-
13636743-patch.txt
patch --strip=4 < 430667-13636743-patch.txt
#在官网对应版本下载Commit.gitdeps.xml,替换
UE4/Engine/Build/Commit.gitdeps.xml
#编译
./Setup.sh && ./GenerateProjectFiles.sh && make
#打开UE
cd ~/UnrealEngine-4.24/Engine/Binaries/Linux && ./UE4Editor
#如果clone下载速度慢,可以使用科学的办法,改域名,请自行百度
git clone https://github.com/carla-simulator/carla
cd ~/carla
./Update.sh
export UE4_ROOT=~/UnrealEngine-4.24

编译carla
到此,carla基本安装完成了,打开后,它会自动编译着色器,别多点鼠标,可能会崩
make PythonAPI ARGS="--python-version=2"
# Change /home/carla/carla/Util/BuildTools/Setup.sh
PY_VERSION_LIST=3 to PY_VERSION_LIST=2
#如果出错,删除Carla目录下的Build重新编译
make launch

界面讲解
输入make launch打开carlaUE4,我们来看一下界面组成
安装完成后,我们可以对其进行简单的设置,点击 编辑->编辑器偏好设置->性能,如图所
示,将显 示 帧 率 和 内 存 以及处 于 背 景 中 时 占 用 较 少 CPU勾选
接着来看主要的显示界面

鼠标左键按住左右是视角左右旋转,前后是移动,右键按住可以视角上下左右旋转,滚轮前
进后退。点击播放就相当于启动了服务端,就能与客户端进行交互了,注意右上还有一小排
按钮
前面三个分别是元素的移动、旋转、拉伸
第四个元素是局部与世间坐标系的切换。当在世间坐标系中时,变换工具将自己与世界的网
格对齐,在局部坐标系下,变换工具将自身与选定参与者的旋转对齐。
后面几个图标是对其和缩放的选项,最后一个图标是相机的移动速度,也就 是 我 们 使 用 鼠
标 移 动 视 角 的 速 度
左侧栏-模式有基础、光源、过长动画、视觉效果、几何体、体积、所有类

这里我们主要使用基础类,充当障碍物,例如我们放置一个立方体,鼠标拖拽立方体元素到
显示界面,我们可以对其进行移动,旋转,拉伸操作

点击播放,就能在场景中看到这个立方体,可以用于目标检测、避障算法的研究
接下来我们再看下面一栏-内容浏览器,有Blueprints、HDMaps、Maps、Static以及道路材
质等元素.
我们首先来看Blueprints,我们主要关注Game(里面主要考虑Spectator)、LevelDesign(路
灯、建筑、防护栏等)、TrafficLight(各种类型的交通信号灯)、Vehicle(各种车辆的蓝
图)、Walkers(各种行人的蓝图)

可以直接拖拽车辆行人的蓝图到视图里,然后给他们安装一个spector
Maps里面有各种小镇的地图,可以直接双击加载
而Static里面有各种各样的元素,可以搭建一个自己的世界
在世界大纲视图中,我们可以看到有所有的元素

其中,我们可以查看车辆生成点,双击后查看
能找到对应id的生成点的位置,还可以对其进行移动、复制操作

点 云 地 图 的 生 成
生成点云地图的前提是有雷达的 rosbag,运行ndt_mapping程序,建立点云地图
正态分布变换(NDT)原理
1. 环 境 的 网 格 化 :NDT算法首先将环境划分为一个个的小网格(体素),每个体素
的大小是固定的。这一步骤将连续的空间离散化,为后续的概率建模打下基础。
2. 计 算 局 部 正 态 分 布 :对于每个体素,算法基于其中包含的点云数据计算出一个局
部的正态分布。这包括计算点云在体素内的均值(即正态分布的均值向量)和协方
差矩阵。均值表示了该体素内点云的空间中心,而协方差矩阵描述了其在空间中的
分布形态和方向。
3. 点 云 配 准 :在进行地图构建或定位时,需要将新采集的点云数据与已知的地图或
前一时刻的点云数据进行配准。配准过程实质上是寻找一个空间变换(包含旋转和
平移),使得新的点云数据与目标(已有地图或点云)之间的匹配程度最高。
NDT通过优化这个变换使得新的点云在目标地图的对应正态分布下的概率最大化
(或者说,是使得其负对数似然最小化)。
4. 迭 代 优 化 :为了找到最优的空间变换,NDT算法采用迭代优化方法,如梯度下降
或牛顿法等。通过计算目标函数(即负对数似然函数)关于变换参数的梯度(或者
雅可比矩阵),逐步调整变换参数,直到找到局部最优解。
在地图构建(Mapping)和定位(Localization)中的应用
地 图 构 建 :在地图构建过程中,ndt_mapping算法通过将连续采集的点
云数据序列配准并融合到一个统一的参考框架中,逐步构建出对环境的全
局表示。每接收到一帧新的点云数据,就利用NDT算法将其与当前地图
进行配准,更新地图信息。
定 位 :在定位过程中,算法利用当前采集的点云数据和已有的地图,通
过NDT算法计算当前位置和姿态的最佳估计。这通常称为“扫描匹配”,是
实现自主导航和路径规划的关键步骤之一。
程序分析
运行之前,需要修改的参数如下
//输入rosbag所在的目录即可
bagPath="/home/wj/Documents/lesson.bag";
//输入rosbag发布的雷达点云的topic
topics.push_back("/ruby128");   if (m.getTopic() == "/ruby128" )

//输入rosbag发布的gpsimu信息
topics.push_back("/gpsimu");
//输入rosbag的第一帧的seq,这里就是ndt建图开始的地方,可以根据自己的需要进行更改
if(points_raw.header.seq<17648){
continue;
} else if(points_raw.header.seq==17648){
flag= true;
}
//输入rosbag的第一帧的seq,这里就是ndt建图结束的地方,可以根据自己的需要进行更改
if(points_raw.header.seq == 18570){ //18570
double filter_res=0.1;  //下采样
string filename ="map.pcd";
//运行程序后,进度显示,这里的922,就是上面的最后一帧的seq减去第一帧的seq
if (m.getTopic() == "/ruby128" ) {
clock_t start_time=clock();
std::cout<<"-------------"<<num_frame<<"/922"<<"-------
---"<<std::endl;
num_frame++;
//地图下采样的精度,越小效果越好,越费时间
double filter_res=0.1;  //下采样
//定位下采样的精度,越小效果越好,越费时间
voxel_grid_filter.setLeafSize(0.1, 0.1, 0.1);
//如果rosbag的雷达点云类型是point_cloud格式,使用
const sensor_msgs::PointCloud::ConstPtr&
points1_raw=m.instantiate<sensor_msgs::PointCloud>(); //
sensor_msgs::PointCloud2 points_raw;
convertPointCloudToPointCloud2(*points1_raw, points_raw);
//如果是point_cloud2格式,使用
const sensor_msgs::PointCloud::ConstPtr&
points1_raw=m.instantiate<sensor_msgs::PointCloud>(); //
sensor_msgs::PointCloud2 points_raw;
points_raw.height = points1_raw->height;
points_raw.width = points1_raw->width;
points_raw.is_bigendian = points1_raw->is_bigendian;
points_raw.point_step = points1_raw->point_step;
points_raw.row_step = points1_raw->row_step;
points_raw.is_dense = points1_raw->is_dense;
points_raw.data.resize(points1_raw->data.size());
for(int i = 0; i < points1_raw->data.size(); i++){
points_raw.data[i] = points1_raw->data[i];

运行程序的步骤,如 果 opencv报 错 ,按照安装autoware时的方式修改版本
号/common/autoware_build_flags/cmake,第21行更改自己的版本
#crtl+f查找include_directories将所有的include_directories加上
{OpenCV_LIBS}Error: You can't use 'macro parameter character #' in math mode
可以在运行的过程中,查看建图效果,订阅point_cloud2这个topic,frame改为map,即可
显示
在得到pcd文件后,可以通过pcl_view来查看生成的pcd文件
生成效果如图所示
}
points_raw.fields.resize(points1_raw->fields.size());
for(int i = 0; i < points1_raw->fields.size(); i++){
points_raw.fields[i] = points1_raw->fields[i];
}
points_raw.header.seq = points1_raw->header.seq;
points_raw.header.stamp = points1_raw->header.stamp;
points_raw.header.frame_id = points1_raw->header.frame_id;
catkin_make
source ./devel/setup.sh
rosrun lidar_localizer ndt_mapping
pcl_view map.pcd

但是这种方式拖拽起来比较麻烦,我们还可以通过将点云按照topic的形式发布到rviz上来实
现,在程序中只需要修改pcd的路径以及提前在rviz中订阅point_cloud2,并且将topic改为
指定的(这里是/pcl_output)以及frame改为PERCEPTION2020
高 精 地 图 的 绘 制
自动驾驶地图框架主要包含以下几个组成部分:
高 精 度 地 图 ( High-Definition Maps, HD Maps) :高精度地图为自动驾驶车辆
提供了详细的道路网络信息,包括但不限于车道级的道路几何、交通标志、路面标
记、交通信号灯状态和地理围栏。这些地图通常以厘米级精度构建,以支持车辆的
精准定位和路径规划。
动 态 数 据 层 :包括实时交通信息、事故报告、路况更新等动态数据。这些信息有
助于自动驾驶系统做出及时反应,如避开拥堵区域或事故现场。
语 义 信 息 层 :提供交通规则和行为预期的语义信息,如右转让行规则、车道使用
规定等。这层信息帮助自动驾驶系统解读复杂的交通环境并作出合规的驾驶决策。
本 地 化 与 更 新 机 制 :为了在高精度地图上准确定位自身位置,自动驾驶车辆需要
利用多种传感器数据(如GPS、激光雷达、摄像头)进行融合定位。同时,地图数
据需要定期更新以反映环境的实时变化,保证导航信息的准确性。
涉及到的关键技术
数 据 采 集 与 处 理 :通过高精度的激光扫描(LIDAR)、摄像头拍摄和其他传感器
收集道路数据,然后通过大规模的数据处理流程生成高精度的三维地图。
SLAM( Simultaneous Localization and Mapping) :即时定位与地图构建技
术,允许车辆在探索未知环境的同时进行自我定位。

地 图 匹 配 ( Map Matching) :将车辆感知到的环境数据与高精度地图进行匹
配,以提高定位的准确性。
云 端 同 步 与 边 缘 计 算 :通过云端数据处理和边缘计算,实时更新和同步地图数
据,以适应道路环境的动态变化。
自动驾驶地图框架面临多项挑战,包括但不限于:
数 据 更 新 :道路环境持续变化,如何快速准确地更新地图信息是一大挑战。
数 据 处 理 和 存 储 :高精度地图数据量巨大,需要有效的数据处理和存储方案。
标 准 化 和 互 操 作 性 :随着自动驾驶技术的发展,建立统一的地图数据标准和确保
不同系统间的互操作性变得尤为重要。
常见的地图格式
NDS (Navigation Data Standard)
NDS是一个国际汽车行业标准,旨在提供一个统一的数据模型和接口,用于汽车导
航系统中地图数据的存储、访问和更新。NDS支持静态地图数据和动态内容的集
成,如实时交通信息。它的设计考虑了不同地区和制造商之间的兼容性,以及对高
效地图数据更新的需求。
强调了标准化、兼容性和数据更新的高效性。支持静态地图数据和动态内容的集
成。
OpenDrive
OpenDrive专注于道路网络的逻辑描述,包括车道、交叉口、交通信号灯和道路标
识等。它是用于道路和交通模拟的开放格式标准,常用于自动驾驶模拟环境中。
OpenDrive提供了丰富的道路几何和拓扑信息,帮助开发者创建详细的虚拟道路环
境。
专注于道路网络的逻辑和几何描述,支持复杂的交叉口、车道信息和交通规则模
拟。
Lanelet2
Lanelet2是由德国慕尼黑工业大学开发,作为开源项目提供,目的是为自动驾驶车
辆提供更精细的路网描述。它通过车道级的地图元素(Lanelets)来描述道路网
络,每个Lanelet代表道路上的一个车道段。Lanelet2支持包括车道线、交通规则
和交通标志在内的细粒度道路属性,并允许集成动态交通信息。Lanelet2强调易用
性和灵活性,支持自定义扩展。
通过车道级别的地图元素描述道路,支持丰富的语义信息,如交通规则和车道使用
规定,以及动态交通信息的集成。

RoadXML
RoadXML是一个针对驾驶模拟器开发的地图格式,旨在支持复杂道路环境和交通
情景的模拟。它包含详细的道路几何数据、道路类型、交通标志和信号等信息。
包含了详细的道路几何信息和模拟交通情景所需的各种数据,适用于ADAS和自动
驾驶算法的开发和测试。
MDF (HERE Map Data Format)
MDF是由HERE  Technologies提供的一种地图格式,专为满足自动驾驶和高级驾
驶辅助系统的高精度地图需求设计。MDF提供了丰富的道路属性、车道信息和环
境特征数据,包括3D地标和详细的道路网络描述。HERE Maps广泛应用于汽车行
业,支持实时交通和道路条件更新。
专为自动驾驶设计,提供详细的道路属性和环境特征数据,支持实时交通和道路条
件更新,适合商业自动驾驶应用。
OpenStreetMap
是一个开放源代码的世界地图数据库项目,提供自由编辑的地图数据。尽管
OpenStreetMap的原始数据不是专为自动驾驶设计的,但它提供了一个丰富的全
球地理信息基础,OSM提供基础的道路网络、地形、兴趣点(POI)等信息,可以
作为自动驾驶地图的一个基础层或补充层。
虽然OSM的精度和实时性可能不满足高级自动驾驶的需求,但它可以用于初步的
导航和路径规划,尤其是在高精度地图覆盖范围外的区域。:OSM数据可以用来
增强其他高精度地图数据,或者作为验证高精度地图准确性的一个参考。
小 结
应 用 范 围 :有的格式更适合商业自动驾驶应用(如MDF),而有的则更侧重于研
究和模拟(如OpenDrive和Lanelet2)。
数 据 详 细 程 度 :不同的格式在道路几何、交通标志、车道信息等方面提供不同级
别的详细程度。
更 新 机 制 :部分格式(如NDS和MDF)设计了高效的数据更新机制,以支持实时
交通信息的集成。
开 放 性 和 兼 容 性 :如Lanelet2是一个开源项目,强调易用性和灵活性,而NDS则
是一个行业标准,注重不同地图数据供应商和汽车制造商之间的兼容性。
地图标注工具:
RoadRunner

2020年最新版可直接标注点云PCD文件,添加语义,可直接导出标准Opendrive,缺点就是
目前语义类别不太完善,导出格式只支持标准OpenDrive。在使用上,高校等科研单位申请
免费。
LGSVL Map Annotation(windows Unity 插件版,需要手动编译)
支持目前的主流地图格式,可导入导出如Apollo Opendrive/标准Opendrive/Autoware
VectorMap/Lanelet2等,缺点是目前只能标注LGSVL提供的一些虚拟环境,使用上是完全开
源的。目前2020.03的版本已经开始支持直接标注点云pcd。
Autocore MapToolBox插 件
AutoCore提供的开源工具,用于标注生成Autoware vector map矢量地图,更新速度快,目
前可标注车道线,路沿,红绿灯,目前已全面支持Lanelet2 ,项目开源
这 里 使 用 roadrunner来 标 注 地 图
首先创建工程,在libary Browser中新建PointCloud文件夹,作为存放点云地图的路径,然
后把pcd文件copy到目录下。
导入点云之前需要设置点云的投影,否则不能导入到Roadrunner。

点击点云,按照下列步骤设置经纬度坐标,设置完成之后点击Use Tranverse Mercator
At生成投影
点击工具栏中点云的图标,鼠标左键将pointsmap文件夹中的点云拖动到主窗口中,画布的
右上角会一直转圈,表明正在导入点云地图,这里比较慢。

点击主窗口中的点云地图,可以在右侧属性窗口中编辑点云显示的属性,可以把点调大调
小,或者是缩放点云反射强度,注意反射强度缩放很重要,能否看得清车道线等道路标志全
靠这个功能。

如果发现点云的大小超出画布,没有显示完全,可以通过以下方式Fit Bounds To
Selected调整画布大小,让点云显示完整。
接下来就可以在点云之上进行车道标注了,RoadrunnerAssets中的RoadStyles自带有一些车
道模型可以直接采用,也可以自定义一些车道。
在工具栏选择车道图标,然后沿着车道边沿点击鼠标右键,这样就会生成一段道路,继续上
述过程就可以得到一条车道。

如果不调整高度,放大缩小的时候感觉路面会移动,调整高度在车道在左下角的小窗口进行
调整,调整完高度之后,对路面横向距离再做微调就可以了。调整的过程就是拖动点对齐到
点云,如果中途需要增加点,可以点击鼠标右键,然后再拖动该点,添加点的方式同样适用
于其它情况(包括道路,路口等)。
点击车道宽度图标可以调节车道宽度,可以先通过标尺工具来测量车道的宽度,然后适当的
进行调整。

导出地图

导出后的文件夹如图所示

高 精 地 图 的 导 入
在编译版carla的import文件夹下新建一个文件夹,例如my_road,并且再建立一个文件夹
asdf和一个json文件,其中,asdf文件夹存放从roadrunner中导出来的所有内容
json中的内容为

接下来在carla根目录执行
这一步时间较长,执行完之后,重启一下carla
再打开carla就会发现Content(内容)中出现了我们的my_road
里面包含三个文件夹
{
"maps": [
{
"name": "asdf",
"source": "./asdf/asdf.fbx",
"use_carla_materials": true,
"xodr": "./asdf/asdf.xodr"
}
],
"props": []
}
make import
make launch

点击Maps/asdf,如图所示
双击asdf就会加载道路

测 试 场 景 的 融 合 搭 建
目标:搭建一个有交互的测试场景
核心:车辆能够按照我们指定的路线行走,能控制他们的路径、速度,即循 迹
1.Python在CARLA下记录ego_vehicle的轨迹
#coding=utf-8
import carla
import pygame
import numpy as np
import math
import csv
from datetime import datetime
global_record_flag = False
file = None
writer = None
filename = ""
#record
def start_recording_trajectory():
global file, writer,filename
now = datetime.now()
filename = now.strftime("record_trajectory_%Y-%m-%d_%H-%M-
%S.csv")
# 打开文件,并写入标题行
file = open(filename, mode='w', newline='')
writer = csv.writer(file)
writer.writerow(['x', 'y', 'z', 'pitch', 'yaw', 'roll'])
print("Recording started.Filename:{}".format(filename))
def record_single_transform(transform):
global writer
if writer:
location = transform.location
rotation = transform.rotation
writer.writerow([location.x, location.y, location.z,
rotation.pitch, rotation.yaw,
rotation.roll])

def sparse_recording(interval=5):
"""
对记录的数据进行稀疏处理。
Args:
- interval: 选择数据点的间隔。
"""
global filename
original_file = filename
sparse_filename = original_file.replace(".csv", "_sparse.csv")
with open(original_file, mode='r', newline='') as infile,
open(sparse_filename, mode='w', newline='') as outfile:
reader = csv.reader(infile)
writer = csv.writer(outfile)
# 读取并写入标题行
writer.writerow(next(reader))
# 选择并写入数据点
for i, row in enumerate(reader):
if i % interval == 0:  # 根据间隔选择数据点
writer.writerow(row)
print("Sparse recording saved to {}".format(sparse_filename))
def stop_recording_trajectory(interval=8):
global file
if file:
file.close()
print("Recording complete.")
if interval > 0:
sparse_recording(interval)
else:
print("No sparse recording applied due to non-positive
interval.")
def pygame_callback(data,obj):# 相机传感器回调,将相机的原始数据重塑为2D
RGB,并应用于PyGame表面
img = np.reshape(np.copy(data.raw_data), (data.height,
data.width, 4))
img = img[:,:,:3]
img = img[:, :, ::-1]
obj.surface = pygame.surfarray.make_surface(img.swapaxes(0,1))

# render
class RenderObject(object):
def __init__(self, width, height):
init_image = np.random.randint(0,255,
(height,width,3),dtype='uint8')
self.surface =
pygame.surfarray.make_surface(init_image.swapaxes(0,1))
class ControlObject(object):
def __init__(self, veh):
# Conrol parameters to store the control state
self._vehicle = veh
self._steer = 0
self._throttle = False
self._brake = False
self._steer = None
self._steer_cache = 0
self._control = carla.VehicleControl()
self._autopilot = True
# 检测键盘输入并且根据输入来设定主车各个控制属性的状态
def parse_control(self, event):
global global_record_flag, file, writer
if event.type == pygame.KEYDOWN:
# 当按下回车键时切换自动驾驶状态
if event.key == pygame.K_RETURN:
self._autopilot = not self._autopilot
self._vehicle.set_autopilot(self._autopilot)
# 按下方向键上键时将油门属性设定为True
if event.key == pygame.K_w:
self._throttle = True
# 按下方向键下键时将刹车属性设定为True
if event.key == pygame.K_s:
self._brake = True
# 按下方向键右键时将方向盘属性设定为1
if event.key == pygame.K_d:
self._steer = 1
# 按下方向键左键时将方向盘属性设定为-1
if event.key == pygame.K_a:
self._steer = -1
# 开始和停止记录

if event.key == pygame.K_r:
global_record_flag = not global_record_flag
if global_record_flag:
start_recording_trajectory()
else:
stop_recording_trajectory()
file = None
writer = None
# 抬起按键时将属性重设为默认值
if event.type == pygame.KEYUP:
if event.key == pygame.K_w:
self._throttle = False
if event.key == pygame.K_s:
self._brake = False
self._control.reverse = False
if event.key == pygame.K_d:
self._steer = None
if event.key == pygame.K_a:
self._steer = None
# 将当前控制属性转化为carla.VehicleControl()的控制信息以应用
def process_control(self):
if self._throttle:
self._control.throttle = min(self._control.throttle +
0.01, 0.4)
self._control.gear = 1
self._control.brake = False
elif not self._brake:
self._control.throttle = 0.0
if self._brake:
# 当按住方向下键并且车辆处于静止状态,切换到倒车档位并加速
velocity = self._vehicle.get_velocity()
if math.sqrt(velocity.x**2 + velocity.y**2 +
velocity.z**2) < 0.01 and not self._control.reverse:
self._control.brake = 0.0
self._control.gear = 2
self._control.reverse = True
self._control.throttle = min(self._control.throttle
+ 0.01, 0.4)
elif self._control.reverse:

self._control.throttle = min(self._control.throttle
+ 0.01, 0.4)
else:
self._control.throttle = 0.0
self._control.brake = min(self._control.brake +
0.3, 1)
else:
self._control.brake = 0.0
if self._steer is not None:
if self._steer == 1:
self._steer_cache += 0.01
if self._steer == -1:
self._steer_cache -= 0.01
min(0.7, max(-0.7, self._steer_cache))
self._control.steer = round(self._steer_cache,1)
else:
if self._steer_cache > 0.0:
self._steer_cache *= 0.2
if self._steer_cache < 0.0:
self._steer_cache *= 0.2
if 0.01 > self._steer_cache > -0.01:
self._steer_cache = 0.0
self._control.steer = round(self._steer_cache,1)
# 将存储在self._control的控制信息应用
self._vehicle.apply_control(self._control)
def main():
client = carla.Client('localhost', 2000)#用户通过Client载体与
python API与仿真环境交互,所以我们第一部就是要创建Client
client.load_world('Town03')#选择加载的地图,03是默认的
client.set_timeout(5.0)#设置一个timeout时间防止连接时间过久
world = client.get_world()#构建的Client来获取仿真世界(World)
# 同步模式设置
settings = world.get_settings()
settings.synchronous_mode = True# 启用同步模式
settings.fixed_delta_seconds = 0.05# 设置每一帧的时间,这里为0.05秒
world.apply_settings(settings)# 应用设置
# 获取蓝图库并设置ego_vehicle蓝图

ego_vehicle_bp =
world.get_blueprint_library().find('vehicle.mercedes-benz.coupe')#
找到奔驰的蓝图
ego_vehicle_bp.set_attribute('color', '0, 0, 200')#给车加上特定的
颜色
# 获取生成点
spawn_points = world.get_map().get_spawn_points()
ego_spawn_point = carla.Transform(carla.Location(x=235.74,
y=-22.26, z=0.990000),
carla.Rotation(pitch=-0.000000,
yaw=90.000000, roll=0.000000))
# 选择生成点并生成车辆
ego_vehicle = world.spawn_actor(ego_vehicle_bp,
ego_spawn_point)#在这个位置生成汽车
# ego_vehicle.set_autopilot(True,8000)#autopliot
# 相机设置
camera_bp =
world.get_blueprint_library().find('sensor.camera.rgb')#找到相机的蓝图
camera_transform = carla.Transform(carla.Location(x=-5, y=0,
z=3),#第二种,可以看全局
carla.Rotation(pitch=-20, yaw=0, roll=0))
camera = world.spawn_actor(camera_bp,
camera_transform,attach_to=ego_vehicle)#安装到车上
# 获得相机画面尺寸
image_w = camera_bp.get_attribute("image_size_x").as_int()
image_h = camera_bp.get_attribute("image_size_y").as_int()
# 初始化渲染的物体和控制的物体
renderObject = RenderObject(image_w, image_h)
controlObject = ControlObject(ego_vehicle)
# 设定camera读取数据后调用回调函数
camera.listen(lambda image: pygame_callback(image,
renderObject))
# pygame初始化用于显示
pygame.init()
font = pygame.font.Font(None, 24)  # 使用Pygame的默认字体,24是字体
大小

gameDisplay = pygame.display.set_mode((image_w,image_h),
pygame.HWSURFACE | pygame.DOUBLEBUF)
gameDisplay.fill((0,0,0))
gameDisplay.blit(renderObject.surface, (0,0))
pygame.display.flip()
crashed = False
# 开始主循环
try:
while not crashed:
world.tick()# 向服务器发送一个tick命令,使仿真进行一步
vehicle_transform = ego_vehicle.get_transform()
#record trajectory
if global_record_flag:
record_single_transform(vehicle_transform)
location_text = "current_location: x:{:.2f},y:{:.2f},z:
{:.2f}".format(vehicle_transform.location.x,
vehicle_transform.location.y, vehicle_transform.location.z)
rotation_text = "current_rotation: pitch:{:.2f},yaw:
{:.2f},roll:{:.2f}".format(vehicle_transform.rotation.pitch,
vehicle_transform.rotation.yaw, vehicle_transform.rotation.roll)
gameDisplay.fill((0, 0, 0))  # 用黑色填充屏幕,清空上一帧的图
像
gameDisplay.blit(renderObject.surface, (0,0))
# 渲染文本
location_surf = font.render(location_text, True, (255,
255, 255))  # 白色文本
rotation_surf = font.render(rotation_text, True, (255,
255, 255))  # 白色文本
# 绘制文本到屏幕
gameDisplay.blit(location_surf, (10, 0))  # 10, 0 是文本
在窗口中的位置
gameDisplay.blit(rotation_surf, (10, 25))  # 在位置文本下
方留出一些空间
# 更新pygame现实
pygame.display.flip()
# 应用当前控制状态
controlObject.process_control()
# 监听按键信息
for event in pygame.event.get():

1.在 process_control中 修 改 控 制 变 量 的 值
# 窗口关闭则退出循环
if event.type == pygame.QUIT:
crashed = True
# 将监听到的按键信息转化成控制信息
controlObject.parse_control(event)
finally:
# 退出前将仿真设置还原为非同步模式
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
print("清理other车辆...")
for vehicle in world.get_actors().filter('*vehicle*'):
vehicle.destroy()
print("other车辆清理完成")
print("关闭Pygame窗口...")
pygame.quit()
print("清理camera...")
camera.destroy()
print("camera清理完成")
if __name__ == '__main__':
try:
main()
except KeyboardInterrupt:
pass
finally:
print('结束仿真')
def process_control(self):
if self._throttle:
self._control.throttle = min(self._control.throttle +
0.01, 0.4)
self._control.gear = 1
self._control.brake = False

2.在 pygame界 面 位 置 显 示
elif not self._brake:
self._control.throttle = 0.0
if self._brake:
# 当按住方向下键并且车辆处于静止状态,切换到倒车档位并加速
velocity = self._vehicle.get_velocity()
if math.sqrt(velocity.x**2 + velocity.y**2 +
velocity.z**2) < 0.01 and not self._control.reverse:
self._control.brake = 0.0
self._control.gear = 2
self._control.reverse = True
self._control.throttle = min(self._control.throttle
+ 0.01, 0.4)
elif self._control.reverse:
self._control.throttle = min(self._control.throttle
+ 0.01, 0.4)
else:
self._control.throttle = 0.0
self._control.brake = min(self._control.brake +
0.3, 1)
else:
self._control.brake = 0.0
if self._steer is not None:
if self._steer == 1:
self._steer_cache += 0.01
if self._steer == -1:
self._steer_cache -= 0.01
min(0.7, max(-0.7, self._steer_cache))
if global_record_flag:
record_single_transform(vehicle_transform)
location_text = "current_location: x:{:.2f},y:{:.2f},z:
{:.2f}".format(vehicle_transform.location.x,
vehicle_transform.location.y, vehicle_transform.location.z)
rotation_text = "current_rotation: pitch:{:.2f},yaw:
{:.2f},roll:{:.2f}".format(vehicle_transform.rotation.pitch,
vehicle_transform.rotation.yaw, vehicle_transform.rotation.roll)

3.关 于 记 录 路 径 的 核 心 代 码
创建文件
gameDisplay.fill((0, 0, 0))  # 用黑色填充屏幕,清空上一帧的图
像
gameDisplay.blit(renderObject.surface, (0,0))
# 渲染文本
location_surf = font.render(location_text, True, (255,
255, 255))  # 白色文本
rotation_surf = font.render(rotation_text, True, (255,
255, 255))  # 白色文本
# 绘制文本到屏幕
gameDisplay.blit(location_surf, (10, 0))  # 10, 0 是文本
在窗口中的位置
gameDisplay.blit(rotation_surf, (10, 25))  # 在位置文本下
方留出一些空间
# 更新pygame现实
pygame.display.flip()
# 开始和停止记录
if event.key == pygame.K_r:
global_record_flag = not global_record_flag
if global_record_flag:
start_recording_trajectory()
else:
stop_recording_trajectory()
file = None
writer = None
def start_recording_trajectory():
global file, writer,filename
now = datetime.now()
filename = now.strftime("record_trajectory_%Y-%m-%d_%H-%M-
%S.csv")
# 打开文件,并写入标题行
file = open(filename, mode='w', newline='')
writer = csv.writer(file)
writer.writerow(['x', 'y', 'z', 'pitch', 'yaw', 'roll'])
print("Recording started.Filename:{}".format(filename))

追加的形式记录文件
停止记录
数据稀疏
while not crashed:
world.tick()# 向服务器发送一个tick命令,使仿真进行一步
vehicle_transform = ego_vehicle.get_transform()
#record trajectory
if global_record_flag:
record_single_transform(vehicle_transform)
location_text = "current_location: x:{:.2f},y:{:.2f},z:
{:.2f}".format(vehicle_transform.location.x,
vehicle_transform.location.y, vehicle_transform.location.z)
rotation_text = "current_rotation: pitch:{:.2f},yaw:
{:.2f},roll:{:.2f}".format(vehicle_transform.rotation.pitch,
vehicle_transform.rotation.yaw, vehicle_transform.rotation.roll)
def record_single_transform(transform):
global writer
if writer:
location = transform.location
rotation = transform.rotation
writer.writerow([location.x, location.y, location.z,
rotation.pitch, rotation.yaw,
rotation.roll])
def stop_recording_trajectory(interval=8):
global file
if file:
file.close()
print("Recording complete.")
if interval > 0:
sparse_recording(interval)
else:
print("No sparse recording applied due to non-positive
interval.")

2.Python在CARLA下复现ego_vehicle的轨迹
完整代码
def sparse_recording(interval=5):
"""
对记录的数据进行稀疏处理。
Args:
- interval: 选择数据点的间隔。
"""
global filename
original_file = filename
sparse_filename = original_file.replace(".csv", "_sparse.csv")
with open(original_file, mode='r', newline='') as infile,
open(sparse_filename, mode='w', newline='') as outfile:
reader = csv.reader(infile)
writer = csv.writer(outfile)
# 读取并写入标题行
writer.writerow(next(reader))
# 选择并写入数据点
for i, row in enumerate(reader):
if i % interval == 0:  # 根据间隔选择数据点
writer.writerow(row)
print("Sparse recording saved to {}".format(sparse_filename))
#coding=utf-8
from agents.navigation.controller import VehiclePIDController
from agents.tools.misc import distance_vehicle
import carla
import csv
import pygame
import numpy as np
import math
from collections import deque
#global_value
waypoints = []
buffer_size = 5
waypoints_deque = deque(maxlen=20000)

waypoint_buffer = deque(maxlen=buffer_size)
FPS = 20
args_lat_hw_dict = {
'K_P': 0.75,  # 提高比例增益,以增强转向响应
'K_D': 0.02,    # 增加微分增益,以减少过冲和震荡
'K_I': 0.4,     # 适当调整积分增益,以减少稳态误差
'dt': 1.0 / FPS}
args_lat_city_dict = {
'K_P': 1.5,
'K_D': 0.2,
'K_I': 0.05,
'dt': 1.0 / FPS}
args_long_hw_dict = {
'K_P': 0.37,
'K_D': 0.024,
'K_I': 0.032,
'dt': 1.0 / FPS}
args_long_city_dict = {
'K_P': 0.15,
'K_D': 0.05,
'K_I': 0.07,
'dt': 1.0 / FPS}
min_distance=0.5
def draw_waypoints(world, points,
z=0.5,thickness=0.05,arrow_size=0.2, color=carla.Color(r=0, g=255,
b=0)):
for point in points:
begin = point.location + carla.Location(z=z)
angle = math.radians(point.rotation.yaw)
end = begin + carla.Location(x=math.cos(angle),
y=math.sin(angle))
world.debug.draw_arrow(begin, end, thickness,arrow_size,
color,life_time=1.0)
def pygame_callback(data,obj):# 相机传感器回调,将相机的原始数据重塑为2D
RGB,并应用于PyGame表面
img = np.reshape(np.copy(data.raw_data), (data.height,
data.width, 4))
img = img[:,:,:3]

img = img[:, :, ::-1]
obj.surface = pygame.surfarray.make_surface(img.swapaxes(0,1))
# 渲染物体
class RenderObject(object):
def __init__(self, width, height):
init_image = np.random.randint(0,255,
(height,width,3),dtype='uint8')
self.surface =
pygame.surfarray.make_surface(init_image.swapaxes(0,1))
#read_csv
def read_waypoints(csv_file_path):
waypoints_raw=[]
with open(csv_file_path, 'r') as file:
reader = csv.reader(file)
next(reader)  # Skip the header
for row in reader:
x, y,z,pitch,yaw,roll = map(float, row)
location = carla.Location(x=x, y=y, z=z)
rotation = carla.Rotation(pitch=pitch, yaw=yaw,
roll=roll)
transform = carla.Transform(location, rotation)
waypoints_raw.append(transform)
return waypoints_raw
#global_planner
def set_path(global_path):
waypoints_deque.clear()
for elem in global_path:
waypoints_deque.append(elem)
#local
waypoint_buffer.clear()
for _ in range(buffer_size):
if waypoints_deque:
waypoint_buffer.append(waypoints_deque.popleft())
else:
break
#control
def run_step(vehicle):

global waypoints, min_distance, waypoints_deque,
waypoint_buffer
world = vehicle.get_world()
# 绘制所有剩余路点以便可视化
draw_waypoints(world, waypoints, z=5, thickness=0.02,
arrow_size=0.1, color=carla.Color(r=0, g=0, b=255))
draw_waypoints(world, waypoint_buffer, z=0.5, thickness=0.05,
arrow_size=0.2, color=carla.Color(r=0, g=255, b=0))
draw_waypoints(world, waypoints_deque, z=0.5, thickness=0.05,
arrow_size=0.2, color=carla.Color(r=199, g=21, b=133))
# 初始车辆控制指令
control = carla.VehicleControl()
target_speed = 7  # 目标速度
args_lat = args_lat_city_dict  # 用于城市驾驶场景的PID参数
args_long = args_long_city_dict
# 如果没有剩余路点,定义车辆停车的行为
if not waypoint_buffer and not waypoints_deque:
control.steer = 0.0
control.throttle = 0.0
control.brake = 1.0
print("所有路点处理完毕,车辆停车")
return control
# 从waypoints_deque填充waypoint_buffer,直到达到缓冲大小或没有更多路点
while len(waypoint_buffer) < buffer_size and waypoints_deque:
waypoint_buffer.append(waypoints_deque.popleft())
# 使用PID控制器计算控制指令
if waypoint_buffer:
target_waypoint = waypoint_buffer[0]
pid_controller = VehiclePIDController(vehicle,
args_lateral=args_lat, args_longitudinal=args_long)
control = pid_controller.run_step(target_speed,
target_waypoint)
# 更新车辆位置
vehicle_transform = vehicle.get_transform()
# 如果车辆接近当前目标路点,则移除waypoint_buffer中的第一个元素

while waypoint_buffer and
distance_vehicle(waypoint_buffer[0], vehicle_transform) <
min_distance:
waypoint_buffer.popleft()
return control
def main():
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
client.load_world('Town03')
world = client.get_world()
# 设置同步模式
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)
blueprint_library = world.get_blueprint_library()
global waypoints
waypoints =
read_waypoints("record_trajectory_right_turnR_sparse.csv")
vehicle_bp = blueprint_library.filter('model3')[0]
spawn_point = waypoints[0]
waypoints.pop(0)
vehicle = world.spawn_actor(vehicle_bp, spawn_point)
vehicle.set_autopilot(False)
print("create vehicle at {}.".format(spawn_point))
set_path(waypoints)
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_transform = carla.Transform(carla.Location(x=-5, y=0,
z=3),carla.Rotation(pitch=-20, yaw=0, roll=0))
camera = world.spawn_actor(camera_bp, camera_transform,
attach_to=vehicle)
# 获得相机画面尺寸
image_w = camera_bp.get_attribute("image_size_x").as_int()
image_h = camera_bp.get_attribute("image_size_y").as_int()
# 初始化渲染的物体和控制的物体
renderObject = RenderObject(image_w, image_h)

# 设定camera读取数据后调用回调函数
camera.listen(lambda image: pygame_callback(image,
renderObject))
# pygame初始化用于显示
pygame.init()
gameDisplay = pygame.display.set_mode((image_w,image_h),
pygame.HWSURFACE | pygame.DOUBLEBUF)
gameDisplay.fill((0,0,0))
gameDisplay.blit(renderObject.surface, (0,0))
pygame.display.flip()
try:
while True:
world.tick()  # 同步模式下的tick调用
control = run_step(vehicle)
# print(control)
vehicle.apply_control(control)
# 更新pygame
gameDisplay.blit(renderObject.surface, (0,0))
pygame.display.flip()
vehicle_location = vehicle.get_location()
dis = math.sqrt((vehicle_location.x-
waypoints[-1].location.x)**2+(vehicle_location.y-
waypoints[-1].location.y)**2)
# print(dis)
if dis < 0.5:
print("到达路径点: ", waypoints[-1].location)
# break  # 当到达当前路径点时,跳出循环,继续下一个点
finally:
# 退出前将仿真设置还原为非同步模式
settings.synchronous_mode = False
settings.fixed_delta_seconds = None
world.apply_settings(settings)
# 清理并恢复设置
vehicle.destroy()
print("关闭Pygame窗口...")
pygame.quit()
print("清理camera...")
camera.destroy()

1.路 径 的 读 取 并 生 成 车 辆
print("camera清理完成")
if __name__ == '__main__':
try:
main()
except KeyboardInterrupt:
pass
finally:
print('结束仿真')
def read_waypoints(csv_file_path):
waypoints_raw=[]
with open(csv_file_path, 'r') as file:
reader = csv.reader(file)
next(reader)  # Skip the header
for row in reader:
x, y,z,pitch,yaw,roll = map(float, row)
location = carla.Location(x=x, y=y, z=z)
rotation = carla.Rotation(pitch=pitch, yaw=yaw,
roll=roll)
transform = carla.Transform(location, rotation)
waypoints_raw.append(transform)
return waypoints_raw
blueprint_library = world.get_blueprint_library()
global waypoints
waypoints =
read_waypoints("record_trajectory_right_turnR_sparse.csv")
vehicle_bp = blueprint_library.filter('model3')[0]
spawn_point = waypoints[0]
waypoints.pop(0)
vehicle = world.spawn_actor(vehicle_bp, spawn_point)
vehicle.set_autopilot(False)
print("create vehicle at {}.".format(spawn_point))
set_path(waypoints)

设置初始的waypoint_buffer与waypoints_deque
2.控 制 的 核 心 代 码
def set_path(global_path):
waypoints_deque.clear()
for elem in global_path:
waypoints_deque.append(elem)
#local
waypoint_buffer.clear()
for _ in range(buffer_size):
if waypoints_deque:
waypoint_buffer.append(waypoints_deque.popleft())
else:
break
#control
def run_step(vehicle):
global waypoints, min_distance, waypoints_deque,
waypoint_buffer
world = vehicle.get_world()
# 绘制所有剩余路点以便可视化
draw_waypoints(world, waypoints, z=5, thickness=0.02,
arrow_size=0.1, color=carla.Color(r=0, g=0, b=255))
draw_waypoints(world, waypoint_buffer, z=0.5, thickness=0.05,
arrow_size=0.2, color=carla.Color(r=0, g=255, b=0))
draw_waypoints(world, waypoints_deque, z=0.5, thickness=0.05,
arrow_size=0.2, color=carla.Color(r=199, g=21, b=133))
# 初始车辆控制指令
control = carla.VehicleControl()
target_speed = 7  # 目标速度
args_lat = args_lat_city_dict  # 用于城市驾驶场景的PID参数
args_long = args_long_city_dict
# 如果没有剩余路点,定义车辆停车的行为
if not waypoint_buffer and not waypoints_deque:
control.steer = 0.0
control.throttle = 0.0

3.画 图 代 码
control.brake = 1.0
print("所有路点处理完毕,车辆停车")
return control
# 从waypoints_deque填充waypoint_buffer,直到达到缓冲大小或没有更多路点
while len(waypoint_buffer) < buffer_size and waypoints_deque:
waypoint_buffer.append(waypoints_deque.popleft())
# 使用PID控制器计算控制指令
if waypoint_buffer:
target_waypoint = waypoint_buffer[0]
pid_controller = VehiclePIDController(vehicle,
args_lateral=args_lat, args_longitudinal=args_long)
control = pid_controller.run_step(target_speed,
target_waypoint)
# 更新车辆位置
vehicle_transform = vehicle.get_transform()
# 如果车辆接近当前目标路点,则移除waypoint_buffer中的第一个元素
while waypoint_buffer and
distance_vehicle(waypoint_buffer[0], vehicle_transform) <
min_distance:
waypoint_buffer.popleft()
return control
def draw_waypoints(world, points,
z=0.5,thickness=0.05,arrow_size=0.2, color=carla.Color(r=0, g=255,
b=0)):
for point in points:
begin = point.location + carla.Location(z=z)
angle = math.radians(point.rotation.yaw)
end = begin + carla.Location(x=math.cos(angle),
y=math.sin(angle))
world.debug.draw_arrow(begin, end, thickness,arrow_size,
color,life_time=1.0)

3.C++实现在CARLA和ROS环境下记录ego_vehicle`的轨迹
首先启动服务端carla
接下来启动ros-bridge,用于发布相机的topic信息,注意打开的是自己的目录
ros-bridge中,有关车辆位置的topic名称为:
可以录一个rosbag,查看一下数据类型
cd ~/carla_0.9.10.1
./CarlaUE4.sh -prefernvidia
cd ~/carla-ros-bridge;source devel/setup.sh;roslaunch
carla_ros_bridge carla_ros_bridge.launch
cd ~/carla-ros-bridge;source devel/setup.sh;roslaunch
carla_ego_vehicle carla_example_ego_vehicle.launch
cd ~/carla-ros-bridge;source devel/setup.sh;roslaunch
carla_manual_control carla_manual_control.launch
/carla/ego_vehicle/odometry

录几秒然后使用rqt_bag打开
查看原始数据
展开具体看看,发现主要是pose和twist,即位置姿态和线速度角速度,这里我们只需要位
置点即可,并且可以忽略高度信息,只需要position的x,y就行了
rosbag record -O my_vehicle_trajectory /carla/ego_vehicle/odometry
rqt_bag my_vehicle_trajectory.bag

由于实车上自动驾驶算法都是c++来完成的,因此我们建立c++工程
#include "ros/ros.h"
#include "nav_msgs/Odometry.h"
#include <fstream>
#include <iostream>
#include <string>
class VehicleTracker {
public:
VehicleTracker() {
odom_sub = nh.subscribe("/carla/ego_vehicle/odometry",
1000, &VehicleTracker::odomCallback, this);
outfile.open("vehicle_trajectory.csv");
outfile << "timestamp,x,y\n";
}
~VehicleTracker() {
outfile.close();
}
void odomCallback(const nav_msgs::Odometry::ConstPtr& msg) {
double x = msg->pose.pose.position.x;
double y = msg->pose.pose.position.y;
double z = msg->pose.pose.position.z;
double timestamp = msg->header.stamp.toSec();
outfile << timestamp << "," << x << "," << y << "," << z <<
"\n";
}
private:
ros::NodeHandle nh;
ros::Subscriber odom_sub;
std::ofstream outfile;
};
int main(int argc, char **argv) {
ros::init(argc, argv, "vehicle_tracker");
VehicleTracker tracker;
ros::spin();
return 0;
}

###

## 推荐学习资源

- [CARLA 官方文档](https://carla.readthedocs.io/)
- [CARLA GitHub](https://github.com/carla-simulator/carla)

## 关联技能点

→ `sensors`、`e2e-ad`、`cv-det`、`ad-safety`、`ad-datasets`、`data-aug`

