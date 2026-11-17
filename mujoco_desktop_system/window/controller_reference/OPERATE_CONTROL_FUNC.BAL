
FUNCTION get_x_y(ain_1 AS FLOAT,ain_2 AS FLOAT,return_xy AS FLOAT())
    DIM x AS INTEGER
    DIM y AS INTEGER
    x=(ain_1-517)
    y=(517-ain_2)
    r=SQR(x*x+y*y)
    IF r>440 THEN
        x=(100*x)/r
        y=(100*y)/r
    ELSE
        x=x/5.12
        y=y/5.12
    ENDIF
    IF x>100 THEN
        x=100
    ENDIF
    IF x<-100 THEN
        x=-100
    ENDIF
    IF y>100 THEN
        y=100
    ENDIF
    IF y<-100 THEN
        y=-100
    ENDIF
    return_xy(0)=x
    return_xy(1)=y
ENDFUNC

FUNCTION calc_alpha(y AS FLOAT,x AS FLOAT) AS FLOAT
    DIM alpha AS FLOAT

    IF x=0 AND y=0 THEN
        RETURN 0
    ELSE
        alpha=ATAN2(y,x)
        ' alpha=alpha+PI/6
        IF alpha<0 THEN
            alpha=alpha+2*PI
        ENDIF
        'IF alpha> 2*PI THEN
        '   alpha=alpha-2*PI
        'ENDIF
        RETURN alpha
    ENDIF
ENDFUNC

FUNCTION calc_motorpos(alpha1 AS FLOAT,alpha2 AS FLOAT,theta1 AS FLOAT,theta2 AS FLOAT,pos AS FLOAT())
    IF alpha1>0 AND alpha1<2*PI/3 THEN
        m11=1.54*theta1*1.1547*SIN(2*PI/3-alpha1)
        m12=1.54*theta1*1.1547*SIN(alpha1)
        m13=1.54*theta1*COS(-PI*4/3+alpha1)
    ELSEIF alpha1>2*PI/3 AND alpha1<4*PI/3 THEN
        m11=1.54*theta1*COS(alpha1)
        m12=1.54*theta1*1.1547*SIN(4*PI/3-alpha1)
        m13=1.54*theta1*1.1547*SIN(alpha1-2*PI/3)
    ELSEIF alpha1>4*PI/3 THEN
        m11=1.54*theta1*1.1547*SIN(alpha1-PI*4/3)
        m12=1.54*theta1*COS(-PI*2/3+alpha1)
        m13=1.54*theta1*1.1547*SIN(2*PI-alpha1)
    ELSE
        m11=1.54*theta1*1.1547*COS(alpha1)
        m12=1.54*theta1*1.1547*COS(-PI*2/3+alpha1)
        m13=1.54*theta1*1.1547*COS(-PI*4/3+alpha1)
    ENDIF
'    IF alpha2<=PI THEN
'        alpha_tmep=alpha2+PI
'    ELSE
'        alpha_tmep=alpha2-PI
'    ENDIF
'    IF alpha_tmep>0 AND alpha_tmep<2*PI/3 THEN
'        m21=1.54*theta2*1.1547*SIN(2*PI/3-alpha_tmep)
'        m22=1.54*theta2*1.1547*SIN(alpha_tmep)
'        m23=0
'    ELSEIF alpha_tmep>2*PI/3 AND alpha_tmep<4*PI/3 THEN
'        m21=0
'        m22=1.54*theta2*1.1547*SIN(4*PI/3-alpha_tmep)
'        m23=1.54*theta2*1.1547*SIN(alpha_tmep-2*PI/3)
'    ELSEIF alpha_tmep>4*PI/3 THEN
'        m21=1.54*theta2*1.1547*SIN(alpha_tmep-PI*4/3)
'        m22=0
'        m23=1.54*theta2*1.1547*SIN(2*PI-alpha_tmep)
'    ELSE
'        m21=1.54*theta2*COS(alpha_tmep)
'        m22=1.54*theta2*COS(-PI*2/3+alpha_tmep)
'        m23=1.54*theta2*COS(-PI*4/3+alpha_tmep)
'    ENDIF

    m21=0
    m22=0
    m23=0


    pos(0)=m11+m21
    pos(1)=m12+m22
    pos(2)=m13+m23

    m14=1.54*theta1*COS(-PI*1/3+alpha1)
    m15=1.54*theta1*COS(-PI+alpha1)
    m16=1.54*theta1*COS(-PI*5/3+alpha1)
    IF alpha2>PI/3 AND alpha2<PI THEN
        m24=1.54*theta2*1.1547*SIN(PI-alpha2)
        m25=1.54*theta2*1.1547*SIN(alpha2-PI/3)
        m26=1.54*theta2*COS(-PI*5/3+alpha2)
    ELSEIF alpha2>PI AND alpha2<5*PI/3 THEN
        m24=1.54*theta2*COS(-PI*1/3+alpha2)
        m25=1.54*theta2*1.1547*SIN(5*PI/3-alpha2)
        m26=1.54*theta2*1.1547*SIN(alpha2-PI)
    ELSEIF alpha2<PI/3 OR alpha2>5*PI/3 THEN
        m24=1.54*theta2*1.1547*SIN(alpha2-PI*5/3)
        m25=1.54*theta2*COS(-PI+alpha2)
        m26=1.54*theta2*1.1547*SIN(PI/3-alpha2)
    ELSE
        m24=1.54*theta2*COS(-PI*1/3+alpha2)
        m25=1.54*theta2*COS(-PI+alpha2)
        m26=1.54*theta2*COS(-PI*5/3+alpha2)
    ENDIF

    pos(3)=m14+1.6*m24
    pos(4)=m15+1.6*m25
    pos(5)=m16+1.6*m26
    'pos(3)=m24
    'pos(4)=m25
    'pos(5)=m26
ENDFUNC
FUNCTION min(x AS FLOAT, y AS FLOAT)AS FLOAT
    IF x>y THEN
        RETURN y
    ELSE
        RETURN x
    ENDIF
ENDFUNC

