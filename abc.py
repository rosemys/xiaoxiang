import streamlit as st
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import pickle  # 用于读取pkl模型文件

# ---------------------- 页面配置（深色主题） ----------------------
st.set_page_config(
    page_title="学生成绩分析与预测系统",
    page_icon="🎓",
    layout="wide"
)

# 深色主题样式（补充main-title和hint-text、result-bar样式，避免渲染异常）
st.markdown("""
    <style>
    .stApp {
        background-color: #1E1E1E;
        color: white;
    }
    .stDataFrame, .stTable {
        background-color: #2D2D2D;
        color: white;
    }
    .stMetric {
        background-color: #2D2D2D;
        padding: 10px;
        border-radius: 5px;
    }
    .stButton > button {
        background-color: #FF4B4B;
        color: white;
    }
    .main-title {
        font-size: 28px;
        font-weight: bold;
        color: white;
        margin-bottom: 10px;
    }
    .hint-text {
        color: #A0A0A0;
        font-size: 14px;
        margin-bottom: 20px;
    }
    .result-bar {
        background-color: #2E7D32;
        color: white;
        padding: 8px;
        border-radius: 4px;
        margin: 10px 0;
        font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------- 模拟专业数据（修正列名：每周平均学时 → 每周学习时长） ----------------------
major_data = pd.DataFrame({
    "专业": ["人工智能", "计算机科学", "大数据管理", "电子商务", "市场营销", "物流管理"],
    "每周学习时长": [25.2, 23.8, 24.5, 22.1, 21.3, 20.7],  # 统一列名，解决KeyError
    "期中考试平均分": [82.5, 80.3, 86.8, 78.2, 75.6, 73.4],
    "期末考试平均分": [85.3, 83.1, 88.5, 80.5, 77.9, 75.7],
    "男生人数": [45, 42, 38, 25, 20, 18],
    "女生人数": [15, 18, 22, 35, 40, 42],
    "平均出勤率": [92.5, 90.8, 98.8, 88.3, 85.7, 83.5]
})

# ---------------------- 加载预训练模型（student_model.pkl） ----------------------
def load_prediction_model():
    try:
        # 读取pkl模型文件
        with open("student_model.pkl", "rb") as f:
            model = pickle.load(f)
        
        return model
    except FileNotFoundError:
        st.error("❌ 未找到 student_model.pkl 文件，请将模型文件放在项目根目录下！")
        return None
    except Exception as e:
        st.error(f"❌ 模型加载失败：{str(e)}")
        return None

# 加载模型
model = load_prediction_model()

# ---------------------- 侧边栏功能 ----------------------
st.sidebar.title("导航菜单")
selected_page = st.sidebar.radio(
    "请选择功能",
    ["项目介绍", "专业成绩分析", "成绩预测"]
)

# ---------------------- 项目介绍界面 ----------------------
if selected_page == "项目介绍":
    st.title("🎓 学生成绩分析与预测系统")
    st.divider()

    st.subheader("📋 项目概述")
    st.write("本项目是一个基于Streamlit的学生成绩分析平台，通过数据可视化和机器学习技术，帮助教育工作者和学生深入了解学业表现，并预测期末考试成绩。")
    
    st.write("### 主要特点：")
    st.markdown("""
    - 📊 **数据可视化**：多维度展示学生学业数据
    - 📈 **专业分析**：按专业/业务的详细统计分析
    - 🤖 **智能预测**：基于预训练机器学习模型的成绩预测
    - 💡 **学习建议**：根据预测结果提供个性化反馈
    """)
    st.divider()

    st.subheader("🎯 项目目标")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 目标一：分析影响因素")
        st.markdown("""
        - 识别关键学习指标
        - 探索成绩相关因素
        - 提供数据驱动决策
        """)
    with col2:
        st.markdown("#### 目标二：可视化展示")
        st.markdown("""
        - 专业业务分析
        - 性别差异研究
        - 学习模式识别
        """)
    with col3:
        st.markdown("#### 目标三：成绩预测")
        st.markdown("""
        - 预训练机器学习模型
        - 个性化预测
        - 及时干预预警
        """)
    st.divider()

    st.subheader("🔧 技术架构")
    tech_cols = st.columns(4)
    with tech_cols[0]:
        st.markdown("**前端框架**")
        st.info("Streamlit")
    with tech_cols[1]:
        st.markdown("**数据处理**")
        st.info("Pandas\nNumPy")
    with tech_cols[2]:
        st.markdown("**可视化**")
        st.info("Plotly\nMatplotlib")
    with tech_cols[3]:
        st.markdown("**机器学习**")
        st.info("Scikit-learn\nPickle模型加载")

    st.subheader("🖼️ 系统界面示例")
    try:
        screenshot = Image.open("app_screenshot.png")
        st.image(screenshot, caption="系统功能界面示例", use_container_width=True)
    except FileNotFoundError:
        st.warning("请将程序界面截图命名为'app_screenshot.png'并放在项目目录下")

# ---------------------- 专业成绩分析界面（列名已统一，无KeyError） ----------------------
elif selected_page == "专业成绩分析":
    st.title("📊 专业数据分析")
    st.divider()

    # 1. 各专业男女性别比例
    st.subheader("1. 各专业男女性别比例")
    col_chart, col_table = st.columns([3, 1])
    with col_chart:
        fig_gender = go.Figure(data=[
            go.Bar(name="女生", x=major_data["专业"], y=major_data["女生人数"], marker_color="#8DD1E1"),
            go.Bar(name="男生", x=major_data["专业"], y=major_data["男生人数"], marker_color="#2F4B7C")
        ])
        fig_gender.update_layout(
            barmode="stack", xaxis_title="", yaxis_title="人数", height=300,
            plot_bgcolor="#1E1E1E", paper_bgcolor="#1E1E1E", font=dict(color="white"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig_gender, use_container_width=True)
    with col_table:
        st.write("**性别比例数据**")
        st.dataframe(
            major_data[["专业", "男生人数", "女生人数"]].rename(columns={"男生人数":"男","女生人数":"女"}),
            hide_index=True, use_container_width=True
        )
    st.divider()

    # 2. 各专业学习指标对比
    st.subheader("2. 各专业学习指标对比")
    col_chart, col_table = st.columns([3, 1])
    with col_chart:
        fig_score = go.Figure()
        fig_score.add_trace(go.Scatter(
            x=major_data["专业"], y=[100]*len(major_data),
            fill="tozeroy", fillcolor="#2D2D2D", mode="lines", line_color="#2D2D2D", showlegend=False
        ))
        fig_score.add_trace(go.Scatter(
            x=major_data["专业"], y=major_data["期末考试平均分"],
            name="期末", line=dict(color="#3CB371", width=3), showlegend=False
        ))
        fig_score.add_trace(go.Scatter(
            x=major_data["专业"], y=major_data["期中考试平均分"],
            name="期中", line=dict(color="#FFA07A", width=2, dash="dash"), showlegend=False
        ))
        fig_score.update_layout(
            xaxis_title="", yaxis_title="分数", height=300,
            plot_bgcolor="#1E1E1E", paper_bgcolor="#1E1E1E", font=dict(color="white")
        )
        st.plotly_chart(fig_score, use_container_width=True)
    with col_table:
        st.write("**评阅数据**")
        st.dataframe(
            major_data[["专业", "期中考试平均分", "期末考试平均分"]],
            hide_index=True, use_container_width=True
        )
    st.divider()

    # 3. 各专业出勤率分析
    st.subheader("3. 各专业出勤率分析")
    col_chart, col_table = st.columns([3, 1])
    with col_chart:
        fig_att = px.bar(
            major_data, x="专业", y="平均出勤率", color="平均出勤率", color_continuous_scale="YlGnBu", height=300
        )
        fig_att.update_layout(
            xaxis_title="", yaxis_title="出勤率(%)", coloraxis_showscale=False,
            plot_bgcolor="#1E1E1E", paper_bgcolor="#1E1E1E", font=dict(color="white")
        )
        st.plotly_chart(fig_att, use_container_width=True)
    with col_table:
        st.write("**出勤率排名**")
        st.dataframe(
            major_data.sort_values("平均出勤率", ascending=False)[["专业", "平均出勤率"]],
            hide_index=True, use_container_width=True
        )
    st.divider()

    # 4. 大数据管理专业专项分析（索引名与数据列名一致，无KeyError）
    st.subheader("4. 大数据管理专业专项分析")
    bigdata = major_data[major_data["专业"] == "大数据管理"].iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("期中平均分", f"{bigdata['期中考试平均分']}分")
    with col2:
        st.metric("期末平均分", f"{bigdata['期末考试平均分']}分")
    with col3:
        st.metric("平均出勤率", f"{bigdata['平均出勤率']}%")
    with col4:
        st.metric("每周学习时长", f"{bigdata['每周学习时长']}小时")  # 列名一致，正常索引
    
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.write("**成绩分布**")
        fig_bd_score = px.bar(
            x=["期中", "期末"], y=[bigdata["期中考试平均分"], bigdata["期末考试平均分"]],
            color_discrete_sequence=["#FFA07A", "#3CB371"], height=250
        )
        fig_bd_score.update_layout(plot_bgcolor="#1E1E1E", paper_bgcolor="#1E1E1E", font=dict(color="white"))
        st.plotly_chart(fig_bd_score, use_container_width=True)
    with col_chart2:
        st.write("**学习时长分布**")
        fig_bd_hour = px.bar(
            x=["每周学习时长"], y=[bigdata["每周学习时长"]], color_discrete_sequence=["#87CEFA"], height=250
        )
        fig_bd_hour.update_layout(plot_bgcolor="#1E1E1E", paper_bgcolor="#1E1E1E", font=dict(color="white"))
        st.plotly_chart(fig_bd_hour, use_container_width=True)

# ---------------------- 成绩预测界面（使用预训练模型 student_model.pkl） ----------------------
elif selected_page == "成绩预测":
    # 标题与提示
    st.markdown('<div class="main-title">🔮 期末成绩预测</div>', unsafe_allow_html=True)
    st.markdown('<div class="hint-text">请输入学生的学习信息，系统将通过预训练模型预测其期末考试分数并提供反馈</div>', unsafe_allow_html=True)
    st.divider()

    # 输入表单（参考图的左右分栏+标签对齐）
    with st.form("prediction_form", clear_on_submit=False):
        # 左右分栏布局
        col_left, col_right = st.columns([1, 1])
        with col_left:
            student_id = st.text_input("学号")
            gender = st.selectbox("性别", ["男", "女"])
            major = st.selectbox("专业", major_data["专业"].tolist())
        with col_right:
            study_hours = st.number_input("每周学习时长(小时)", min_value=0.0, max_value=50.0, step=0.5, value=14.5)
            attendance = st.number_input("上课出勤率(%)", min_value=0.0, max_value=100.0, step=1.0, value=0.0)
            midterm_score = st.number_input("期中考试分数", min_value=0.0, max_value=100.0, step=1.0, value=4.0)
            homework_rate = st.number_input("作业完成率(%)", min_value=0.0, max_value=100.0, step=1.0, value=0.0)
        
        # 预测按钮
        submit_btn = st.form_submit_button("预测期末考试")

    # 预测结果区域（使用预训练模型）
    if submit_btn:
        # 先判断模型是否加载成功
        if model is None:
            st.error("无法进行预测，请先确保 student_model.pkl 模型文件存在并加载成功！")
        else:
            # 构造模型输入数据（与训练时的特征顺序一致：每周学习时长、上课出勤率、期中考试分数、作业完成率）
            input_features = np.array([[study_hours, attendance, midterm_score, homework_rate]])
            
            # 使用预训练模型进行预测
            try:
                predicted_score = model.predict(input_features)[0]
                # 限制分数范围在0-100之间，并保留1位小数
                predicted_score = round(min(100, max(0, predicted_score)), 1)

                # 预测结果展示
                st.subheader("📊 预测结果")
                # 绿色进度条样式展示分数
                st.markdown(f'<div class="result-bar">预测期末成绩：{predicted_score}分</div>', unsafe_allow_html=True)
                
                # 图片反馈（匹配参考图风格）
                if predicted_score >= 60:
                    st.success("🎉 恭喜你，预测成绩及格！继续保持优秀的学习状态~")
                    try:
                        congrats_img = Image.open("congrats.png")  # 本地恭喜图片
                        st.image(congrats_img, use_column_width=True)
                    except FileNotFoundError:
                        # 备用网络烟花图（与参考图一致）
                        st.image("https://images.unsplash.com/photo-1518481612222-68bbe828ecd1?q=80&w=1000&auto=format&fit=crop", use_column_width=True)
                else:
                    st.warning("💪 别灰心，继续努力！你的成绩还有很大提升空间，建议增加学习时长、提高出勤率~")
                    try:
                        encourage_img = Image.open("encourage.png")  # 本地鼓励图片
                        st.image(encourage_img, use_column_width=True)
                    except FileNotFoundError:
                        # 备用网络鼓励图片
                        st.image("https://img.icons8.com/fluency/500/keep-going.png", width=400)
            except Exception as e:
                st.error(f"❌ 预测失败：{str(e)}，请确保输入特征与模型训练时一致！")
