import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 🎨 CSS
# ============================================================
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
*{font-family:'Poppins',sans-serif}
.main-header{background:linear-gradient(135deg,#0a1628,#1a3a5c,#0d4f6e);padding:2rem;border-radius:15px;text-align:center;border:1px solid rgba(0,180,216,0.3);margin-bottom:1.5rem;box-shadow:0 10px 40px rgba(0,0,0,0.3)}
.main-header h1{color:#00b4d8;font-size:2.2rem;font-weight:700}
.main-header p{color:#90e0ef}
.mc{background:linear-gradient(135deg,#0d1b2a,#1b2838);border:1px solid rgba(0,180,216,0.2);border-radius:12px;padding:1.2rem;text-align:center;transition:all 0.3s}
.mc:hover{border-color:#00b4d8;transform:translateY(-3px)}
.mv{font-size:1.8rem;font-weight:700;color:#00b4d8}
.ml{font-size:0.8rem;color:#90e0ef}
.rl{color:#00ff88!important}.rm{color:#ffaa00!important}.rh{color:#ff6644!important}.rc{color:#ff0044!important}
.sh{color:#00b4d8;font-size:1.3rem;font-weight:600;border-left:4px solid #00b4d8;padding-left:1rem;margin:1.5rem 0 0.8rem}
.ab{padding:1rem 1.5rem;border-radius:10px;margin:0.8rem 0;font-weight:500}
.ac{background:rgba(255,0,68,0.15);border:1px solid #ff0044;color:#ff6688}
.aw{background:rgba(255,170,0,0.15);border:1px solid #ffaa00;color:#ffcc44}
.as{background:rgba(0,255,136,0.15);border:1px solid #00ff88;color:#66ffaa}
div[data-testid="stSidebar"]{background:linear-gradient(180deg,#0a1628,#0d1b2a)}
</style>""", unsafe_allow_html=True)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Flood Monitor", page_icon="🌊", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<div class="main-header"><h1>🌊 Flood Disaster Monitoring System</h1><p>Real-time ML-based Flood Risk Assessment</p></div>""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL + DATA
# ============================================================
@st.cache_resource
def load_model():
    with open('flood_model.pkl', 'rb') as f:
        return pickle.load(f)
@st.cache_data
def load_data():
    return pd.read_csv('flood_dataset.csv')
try:
    pkg = load_model()
    model = pkg['model']
    scaler = pkg['scaler']
    le = pkg['label_encoder']
    feature_names = pkg['feature_names']
    best_name = pkg['best_model_name']
    results = pkg['model_results']
    df = load_data()
    LOADED = True
except FileNotFoundError:
    LOADED = False
    st.error("❌ Model ya data nahi mila! Pehle terminal mein `python train_model.py` run karo.")

# ============================================================
# NAVIGATION
# ============================================================
if LOADED:
    page = st.sidebar.radio("🧭 Navigation", ["🏠 Dashboard", "📊 Data", "🔍 EDA", "🤖 Model Results", "🎯 Predictor", "🗺️ Risk Map"], label_visibility="collapsed")

    # ── DASHBOARD ──
    if page == "🏠 Dashboard":
        st.markdown('<div class="sh">Dashboard</div>', unsafe_allow_html=True)
        total=len(df); crit=len(df[df['flood_risk']=='Critical']); high=len(df[df['flood_risk']=='High']); mod=len(df[df['flood_risk']=='Moderate']); low=len(df[df['flood_risk']=='Low'])
        c1,c2,c3,c4,c5=st.columns(5)
        c1.markdown(f'<div class="mc"><div class="mv">{total:,}</div><div class="ml">Total</div></div>',unsafe_allow_html=True)
        c2.markdown(f'<div class="mc"><div class="mv rc">{crit}</div><div class="ml">Critical</div></div>',unsafe_allow_html=True)
        c3.markdown(f'<div class="mc"><div class="mv rh">{high}</div><div class="ml">High</div></div>',unsafe_allow_html=True)
        c4.markdown(f'<div class="mc"><div class="mv rm">{mod}</div><div class="ml">Moderate</div></div>',unsafe_allow_html=True)
        c5.markdown(f'<div class="mc"><div class="mv rl">{low}</div><div class="ml">Low</div></div>',unsafe_allow_html=True)
        
        col1,col2=st.columns(2)
        with col1:
            fig=px.pie(df,names='flood_risk',category_orders={'flood_risk':['Low','Moderate','High','Critical']},color='flood_risk',color_discrete_map={'Low':'#00ff88','Moderate':'#ffaa00','High':'#ff6644','Critical':'#ff0044'},hole=0.4)
            fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),title="Risk Distribution",legend=dict(orientation="h",y=-0.1))
            st.plotly_chart(fig,use_container_width=True)
        with col2:
            fig2=px.scatter(df.sample(800,random_state=42),x='rainfall_24h_mm',y='water_level_m',color='flood_risk',color_discrete_map={'Low':'#00ff88','Moderate':'#ffaa00','High':'#ff6644','Critical':'#ff0044'},opacity=0.6)
            fig2.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),title="Rainfall vs Water Level")
            st.plotly_chart(fig2,use_container_width=True)
        
        fig3=px.histogram(df,x='date',color='flood_risk',color_discrete_map={'Low':'#00ff88','Moderate':'#ffaa00','High':'#ff6644','Critical':'#ff0044'},nbins=50)
        fig3.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),title="Timeline",bargap=0.05)
        st.plotly_chart(fig3,use_container_width=True)

    # ── DATA EXPLORER ──
    elif page == "📊 Data":
        st.markdown('<div class="sh">Dataset Explorer</div>',unsafe_allow_html=True)
        st.write(f"**Shape:** {df.shape} | **Missing:** {df.isnull().sum().sum()}")
        st.dataframe(df.head(200),use_container_width=True,height=500)

    # ── EDA ──
    elif page == "🔍 EDA":
        st.markdown('<div class="sh">Exploratory Analysis</div>',unsafe_allow_html=True)
        t1,t2,t3=st.tabs(["📈 Distributions","🔥 Correlations","🗺️ Regional"])
        with t1:
            feat=st.selectbox("Feature",['rainfall_24h_mm','water_level_m','river_flow_m3s','soil_moisture_pct','drainage_capacity_pct','groundwater_level_m'])
            fig=px.box(df,x='flood_risk',y=feat,color='flood_risk',color_discrete_map={'Low':'#00ff88','Moderate':'#ffaa00','High':'#ff6644','Critical':'#ff0044'},points='outliers')
            fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
        with t2:
            nc=['rainfall_24h_mm','water_level_m','river_flow_m3s','soil_moisture_pct','temperature_c','humidity_pct','wind_speed_kmh','elevation_m','distance_from_river_km','drainage_capacity_pct','previous_flood_count','groundwater_level_m','vegetation_cover_pct']
            fig=px.imshow(df[nc].corr(),text_auto='.2f',color_continuous_scale='RdBu_r',aspect='auto')
            fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef',size=9),height=600)
            st.plotly_chart(fig,use_container_width=True)
        with t3:
            c1,c2=st.columns(2)
            with c1:
                rr=pd.crosstab(df['region'],df['flood_risk'],normalize='index')*100
                rr=rr[['Low','Moderate','High','Critical']]
                fig=px.bar(rr,barmode='stack',color_discrete_map={'Low':'#00ff88','Moderate':'#ffaa00','High':'#ff6644','Critical':'#ff0044'})
                fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),title="Risk by Region (%)")
                st.plotly_chart(fig,use_container_width=True)
            with c2:
                sr=pd.crosstab(df['season'],df['flood_risk'],normalize='index')*100
                sr=sr[['Low','Moderate','High','Critical']]
                fig=px.bar(sr,barmode='stack',color_discrete_map={'Low':'#00ff88','Moderate':'#ffaa00','High':'#ff6644','Critical':'#ff0044'})
                fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),title="Risk by Season (%)")
                st.plotly_chart(fig,use_container_width=True)

    # ── MODEL RESULTS ──
    elif page == "🤖 Model Results":
        st.markdown('<div class="sh">Model Training Results</div>',unsafe_allow_html=True)
        st.success(f"🏆 Best Model: {best_name}")
        table=[{'Model':n,'Accuracy':f"{r['accuracy']:.4f}",'F1':f"{r['f1_macro']:.4f}",'Precision':f"{r['precision']:.4f}",'Recall':f"{r['recall']:.4f}",'CV':f"{r['cv_mean']:.4f}±{r['cv_std']:.4f}",'Time':f"{r['time']:.1f}s"} for n,r in results.items()]
        st.dataframe(pd.DataFrame(table),use_container_width=True,hide_index=True)
        
        t1,t2=st.tabs(["📊 Comparison","⭐ Features"])
        with t1:
            fig=go.Figure()
            for m,l,c in [('accuracy','Accuracy','#00b4d8'),('f1_macro','F1','#48cae4'),('precision','Precision','#90e0ef'),('recall','Recall','#ade8f4')]:
                fig.add_trace(go.Bar(name=l,x=list(results.keys()),y=[results[n][m] for n in results],marker_color=c))
            fig.update_layout(barmode='group',template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),yaxis=dict(range=[0.4,1.05]),legend=dict(orientation="h",y=-0.2))
            st.plotly_chart(fig,use_container_width=True)
        with t2:
            if hasattr(model,'feature_importances_'):
                imp=model.feature_importances_; idx=np.argsort(imp)[-12:][::-1]
                fig=px.bar(x=imp[idx],y=[feature_names[i] for i in idx],orientation='h',color=imp[idx],color_continuous_scale='Teal')
                fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),title="Top 12 Features",showlegend=False)
                st.plotly_chart(fig,use_container_width=True)

    # ── PREDICTOR ──
    elif page == "🎯 Predictor":
        st.markdown('<div class="sh">Real-Time Risk Predictor</div>',unsafe_allow_html=True)
        c1,c2,c3=st.columns(3)
        with c1:
            st.markdown("**🌧️ Weather**")
            rainfall=st.number_input("Rainfall 24h (mm)",0.0,800.0,150.0)
            temp=st.number_input("Temperature (°C)",-10.0,55.0,28.0)
            humidity=st.slider("Humidity (%)",0,100,75)
            wind=st.number_input("Wind (km/h)",0.0,150.0,15.0)
        with c2:
            st.markdown("**🌊 Hydrology**")
            wl=st.number_input("Water Level (m)",0.0,20.0,4.0)
            rf=st.number_input("River Flow (m³/s)",0.0,2000.0,300.0)
            sm=st.slider("Soil Moisture (%)",0,100,60)
            gw=st.number_input("Groundwater (m)",0.0,15.0,3.0)
        with c3:
            st.markdown("**🗺️ Geography**")
            region=st.selectbox("Region",['Coastal','Riverine','Urban','Mountain','Plain'])
            soil=st.selectbox("Soil",['Clay','Sandy','Loam','Silt','Rocky'])
            season=st.selectbox("Season",['Monsoon','Summer','Winter','Spring'])
            elev=st.number_input("Elevation (m)",0,5000,50)
            dist=st.number_input("River Dist (km)",0.0,50.0,3.0)
            drain=st.slider("Drainage (%)",10,100,55)
            veg=st.slider("Vegetation (%)",0,95,30)
            pf=st.number_input("Prev Floods",0,20,2)
        
        if st.button("🔮 Predict",type="primary",use_container_width=True):
            cat_orig=['region','soil_type','season']
            num_orig=[c for c in df.columns if c not in ['date','location_id','risk_score','flood_risk']+cat_orig]
            inp={'rainfall_24h_mm':rainfall,'water_level_m':wl,'river_flow_m3s':rf,'soil_moisture_pct':sm,'temperature_c':temp,'humidity_pct':humidity,'wind_speed_kmh':wind,'elevation_m':elev,'distance_from_river_km':dist,'drainage_capacity_pct':drain,'previous_flood_count':pf,'groundwater_level_m':gw,'vegetation_cover_pct':veg,'region':region,'soil_type':soil,'season':season}
            inp_df=pd.DataFrame([inp])
            inp_cat=pd.get_dummies(inp_df[cat_orig],drop_first=True)
            all_cat=[c for c in feature_names if c not in num_orig]
            for col in all_cat:
                if col not in inp_cat.columns: inp_cat[col]=0
            inp_cat=inp_cat[all_cat]
            inp_final=pd.concat([inp_df[num_orig],inp_cat],axis=1)[feature_names]
            inp_final[num_orig]=scaler.transform(inp_final[num_orig])
            pred=model.predict(inp_final)
            probs=model.predict_proba(inp_final)[0]
            label=le.inverse_transform(pred)[0]
            pd_dict={le.classes_[i]:probs[i] for i in range(len(le.classes_))}
            
            cls={'Low':('as','✅ LOW RISK'),'Moderate':('aw','⚡ MODERATE'),'High':('aw','⚠️ HIGH'),'Critical':('ac','🚨 CRITICAL')}
            ac,em=cls[label]
            st.markdown(f'<div class="ab {ac}" style="text-align:center;font-size:1.3rem;padding:1.5rem;">{em}<br><span style="font-size:2rem;font-weight:700;">{label.upper()}</span></div>',unsafe_allow_html=True)
            
            c1,c2=st.columns(2)
            with c1:
                for lb,pr in pd_dict.items():
                    cl={'Low':'#00ff88','Moderate':'#ffaa00','High':'#ff6644','Critical':'#ff0044'}[lb]
                    st.markdown(f'<div style="display:flex;justify-content:space-between;color:#90e0ef;font-size:0.9rem;"><span><strong>{lb}</strong></span><span>{pr*100:.1f}%</span></div><div style="height:8px;border-radius:4px;background:#1b2838;margin:3px 0 10px 0;"><div style="height:100%;border-radius:4px;width:{pr*100}%;background:{cl};"></div></div>',unsafe_allow_html=True)
            with c2:
                rn={'Low':1,'Moderate':2,'High':3,'Critical':4}[label]
                cl={'Low':'#00ff88','Moderate':'#ffaa00','High':'#ff6644','Critical':'#ff0044'}[label]
                fig=go.Figure(go.Indicator(mode="gauge+number",value=rn,domain={'x':[0,1],'y':[0,1]},title={'text':'Risk Gauge'},gauge={'axis':{'range':[0,4],'ticktext':['','Low','Mod','High','Crit'],'tickvals':[0,1,2,3,4],'tickfont':{'color':'#90e0ef'}},'bar':{'color':cl},'steps':[{'range':[0,1],'color':'rgba(0,255,136,0.1)'},{'range':[1,2],'color':'rgba(255,170,0,0.1)'},{'range':[2,3],'color':'rgba(255,102,68,0.1)'},{'range':[3,4],'color':'rgba(255,0,68,0.1)'}]}))
                fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),height=300,margin=dict(l=20,r=20,t=40,b=20))
                st.plotly_chart(fig,use_container_width=True)
            
            recs={'Low':['✅ Routine monitoring','✅ No action needed'],'Moderate':['⚡ Increase monitoring','⚡ Check drainage'],'High':['⚠️ Activate emergency','⚠️ Issue warnings','⚠️ Prepare evacuation'],'Critical':['🚨 IMMEDIATE EVACUATION','🚨 Activate shelters','🚨 Deploy rescue teams']}
            st.markdown("**💡 Recommendations**")
            for r in recs[label]: st.markdown(r)

    # ── RISK MAP ──
    elif page == "🗺️ Risk Map":
        st.markdown('<div class="sh">Simulated Risk Heatmap</div>',unsafe_allow_html=True)
        sf=st.selectbox("Season",['Monsoon','Summer','Winter','Spring'])
        gs=st.slider("Resolution",10,40,25)
        np.random.seed(42)
        sm_m={'Monsoon':1.6,'Summer':0.8,'Winter':0.5,'Spring':0.9}[sf]
        x=np.linspace(0,10,gs);y=np.linspace(0,10,gs)
        Xg,Yg=np.meshgrid(x,y)
        rd=np.abs(Yg-5-np.sin(Xg)*1.5);el=5+(Xg-5)**2*0.3+(Yg-5)**2*0.2
        rg=np.clip((1/(rd+0.3))*sm_m*3-el*0.05+np.random.normal(0,2,(gs,gs)),0,45)
        rn=np.vectorize(lambda s:0 if s<15 else 1 if s<25 else 2 if s<35 else 3)(rg)
        fig=go.Figure(go.Heatmap(z=rn,x=x,y=y,colorscale=[[0,'#00ff88'],[0.33,'#ffaa00'],[0.66,'#ff6644'],[1,'#ff0044']],zmin=0,zmax=3,showscale=False))
        for lb,cl in zip(['Low','Moderate','High','Critical'],['#00ff88','#ffaa00','#ff6644','#ff0044']):
            fig.add_trace(go.Scatter(x=[None],y=[None],mode='markers',marker=dict(color=cl,size=12),name=lb))
        fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',font=dict(color='#90e0ef'),height=550,title=f"Risk Map — {sf}",legend=dict(orientation="h",y=-0.12,x=0.5,xanchor="center"))
        st.plotly_chart(fig,use_container_width=True)

st.markdown("---")
st.markdown("""<div style="text-align:center;color:#48cae4;font-size:0.8rem;padding:1rem;">🌊 Flood Disaster Monitoring System | VS Code Edition</div>""",unsafe_allow_html=True)