#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>

// CPU adapter for Playground PandaPickCube (pick.py, Apache-2.0).
static double dist(const double *x,const double *y,int n){
    double s=0;
    for(int j=0;j<n;j++) s+=(x[j]-y[j])*(x[j]-y[j]);
    return sqrt(s);
}
void step_batch(mjModel *m, mjData **ds, int n, int site,int box, float *actions,
                float *obs, float *out, double *w, int *age, int *reached,
                double *init, float *first, int autoreset){
    const double eye[6]={1,0,0,0,1,0};
    #pragma omp parallel for schedule(static) num_threads(5)
    for(int i=0;i<n;i++){
        mjData *d=ds[i];
        double *q=d->qpos,*x=d->xpos+3*box,*g=d->site_xpos+3*site;
        double *b=d->xmat+9*box,*t=d->mocap_pos;
        float *o=obs+i*66, *r=out+i*6;
        for(int j=0;j<8;j++){
            double a=fmin(1,fmax(-1,actions[i*8+j]));
            d->ctrl[j]=fmax(m->actuator_ctrlrange[2*j],fmin(m->actuator_ctrlrange[2*j+1],d->ctrl[j]+0.04*a));
        }
        for(int k=0;k<4;k++) mj_step(m,d);
        double gap=dist(x,g,3);
        reached[i]|=gap<0.012;
        double target=1-tanh(5*(0.9*dist(t,x,3)+0.1*dist(eye,b,6)));
        int clear=d->sensordata[0]<=0 && d->sensordata[1]<=0 && d->sensordata[2]<=0;
        r[0]=w[0]*(1-tanh(5*gap))+w[1]*target*reached[i]+w[2]*clear+w[3]*(1-tanh(dist(q,m->key_qpos,7)));
        int lost=fabs(x[0])>1 || fabs(x[1])>1 || fabs(x[2])>1 || x[2]<0;
        age[i]++;
        r[1]=lost || age[i]>=150;
        r[2]=!lost && age[i]>=150;
        r[3]=gap; r[4]=q[11]; r[5]=dist(q+9,t,3);
        for(int j=0;j<16;j++) o[j]=q[j];
        for(int j=0;j<15;j++) o[16+j]=d->qvel[j];
        for(int j=0;j<3;j++){
            o[31+j]=g[j];o[46+j]=x[j]-g[j];o[49+j]=t[j]-x[j];
        }
        for(int j=0;j<6;j++){
            o[34+j]=d->site_xmat[9*site+j+3];o[40+j]=b[j+3];o[52+j]=eye[j]-b[j];
        }
        for(int j=0;j<8;j++)o[58+j]=d->ctrl[j]-q[j];
        if(autoreset && r[1]){
            mj_resetDataKeyframe(m,d,0);
            memcpy(q,init+i*19,16*sizeof(double));
            memcpy(t,init+i*19+16,3*sizeof(double));
            memcpy(o,first+i*66,66*sizeof(float));
            age[i]=0;
            // BraxAutoResetWrapper resets data and obs, keeping info.
        }
    }
}
