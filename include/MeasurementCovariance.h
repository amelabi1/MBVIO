#pragma once
#include <Eigen/Dense>
#include <vector>
#include <map>
#include <stdexcept>
#include <cmath>

namespace measurement_covariance {
inline Eigen::Matrix3d skew(const Eigen::Vector3d& a) {
    Eigen::Matrix3d m; m<<0,-a.z(),a.y(),a.z(),0,-a.x(),-a.y(),a.x(),0;return m;
}
struct PixelPair { Eigen::Vector2d previous,current; };
struct EulerEndpointPixelPair { Eigen::Vector2d current,previous; double dt=0; };
struct PixelTriplet {
    Eigen::Vector2d current,previous,previous2;
    double current_time=0,previous_time=0,previous2_time=0;
};
struct Endpoint {
    Eigen::Vector3d b,bdot,q;
    Eigen::Matrix<double,3,2> jqcurrent,jqprevious,jqprevious2;
};

inline Endpoint eulerEndpoint(const EulerEndpointPixelPair& p,
    const Eigen::Matrix3d& ki,const Eigen::Vector3d& w) {
    if (!(p.dt>0) || !std::isfinite(p.dt))
        throw std::runtime_error("Euler endpoint requires a positive interval");
    const Eigen::Vector3d z(p.current.x(),p.current.y(),1);
    const Eigen::Vector3d zd((p.current.x()-p.previous.x())/p.dt,
        (p.current.y()-p.previous.y())/p.dt,0);
    const Eigen::Vector3d u=ki*z,d=ki*zd;
    const double r=u.norm();
    if (!(r>1e-9) || !std::isfinite(r))
        throw std::runtime_error("Invalid Euler endpoint geometry");
    Endpoint out;out.b=u/r;
    const Eigen::Matrix3d P=Eigen::Matrix3d::Identity()-out.b*out.b.transpose();
    out.bdot=P*d/r;
    const auto ap=ki.leftCols<2>().eval();
    const Eigen::Matrix<double,3,2> jb=P*ap/r;
    const Eigen::Matrix3d ju=-((P*d)*out.b.transpose()+out.b.dot(d)*P+
        out.b*d.transpose()*P)/(r*r);
    const Eigen::Matrix<double,3,2> jdcurrent=ju*ap+P*ap/(p.dt*r);
    const Eigen::Matrix<double,3,2> jdprevious=-P*ap/(p.dt*r);
    const Eigen::Matrix3d qb=-skew(out.bdot+w.cross(out.b))+
        skew(out.b)*skew(w);
    out.jqcurrent=qb*jb+skew(out.b)*jdcurrent;
    out.jqprevious=skew(out.b)*jdprevious;
    out.jqprevious2.setZero();
    out.q=out.b.cross(out.bdot+w.cross(out.b));
    return out;
}

inline Eigen::Vector3d middlePixelWeights(double current_time,
    double previous_time, double previous2_time) {
    const double h1 = current_time - previous_time;
    const double h2 = previous_time - previous2_time;
    if (!(h1 > 0.0) || !(h2 > 0.0) || !std::isfinite(h1) || !std::isfinite(h2))
        throw std::runtime_error("Central differentiation requires increasing timestamps");
    return {h2 / (h1 * (h1 + h2)),
            (h1 - h2) / (h1 * h2),
            -h1 / (h2 * (h1 + h2))};
}

inline Eigen::Vector3d endpointPixelWeights(double current_time,
    double previous_time,double previous2_time) {
    const double h1=current_time-previous_time;
    const double h2=previous_time-previous2_time;
    if (!(h1>0) || !(h2>0) || !std::isfinite(h1) || !std::isfinite(h2))
        throw std::runtime_error("Endpoint differentiation requires increasing timestamps");
    return Eigen::Vector3d(
        (2*h1+h2)/(h1*(h1+h2)),
        -(h1+h2)/(h1*h2),
        h1/(h2*(h1+h2)));
}

inline Endpoint endpoint(const PixelTriplet& p,const Eigen::Matrix3d& ki,
    const Eigen::Vector3d& w) {
    const Eigen::Vector3d weights=endpointPixelWeights(
        p.current_time,p.previous_time,p.previous2_time);
    const Eigen::Vector3d z(p.current.x(),p.current.y(),1);
    const Eigen::Vector3d zd=
        weights.x()*Eigen::Vector3d(p.current.x(),p.current.y(),1)+
        weights.y()*Eigen::Vector3d(p.previous.x(),p.previous.y(),1)+
        weights.z()*Eigen::Vector3d(p.previous2.x(),p.previous2.y(),1);
    const Eigen::Vector3d u=ki*z,d=ki*zd;
    const double r=u.norm();
    if (!(r>1e-9) || !std::isfinite(r))
        throw std::runtime_error("Invalid endpoint covariance geometry");
    Endpoint out;out.b=u/r;
    const Eigen::Matrix3d P=Eigen::Matrix3d::Identity()-out.b*out.b.transpose();
    out.bdot=P*d/r;
    const auto ap=ki.leftCols<2>().eval();
    const Eigen::Matrix<double,3,2> jb=P*ap/r;
    const Eigen::Matrix3d ju=-((P*d)*out.b.transpose()+out.b.dot(d)*P+
        out.b*d.transpose()*P)/(r*r);
    const Eigen::Matrix<double,3,2> jdcurrent=ju*ap+weights.x()*P*ap/r;
    const Eigen::Matrix<double,3,2> jdprevious=weights.y()*P*ap/r;
    const Eigen::Matrix<double,3,2> jdprevious2=weights.z()*P*ap/r;
    const Eigen::Matrix3d qb=-skew(out.bdot+w.cross(out.b))+
        skew(out.b)*skew(w);
    out.jqcurrent=qb*jb+skew(out.b)*jdcurrent;
    out.jqprevious=skew(out.b)*jdprevious;
    out.jqprevious2=skew(out.b)*jdprevious2;
    out.q=out.b.cross(out.bdot+w.cross(out.b));
    return out;
}
struct Midpoint {
    Eigen::Vector3d b,bdot,q;
    Eigen::Matrix<double,3,2> jb,jdminus,jdplus,jqminus,jqplus;
};
inline Midpoint midpoint(const PixelPair& p,const Eigen::Matrix3d& ki,double h,const Eigen::Vector3d& w) {
    const Eigen::Vector3d zm(.5*(p.previous.x()+p.current.x()),.5*(p.previous.y()+p.current.y()),1);
    const Eigen::Vector3d zd((p.current.x()-p.previous.x())/h,(p.current.y()-p.previous.y())/h,0);
    const Eigen::Vector3d u=ki*zm,d=ki*zd;
    const double r=u.norm();
    if (!(h>0) || !(r>1e-9)) throw std::runtime_error("Invalid midpoint covariance geometry");
    Midpoint out;out.b=u/r;
    const Eigen::Matrix3d P=Eigen::Matrix3d::Identity()-out.b*out.b.transpose();
    out.bdot=P*d/r;
    const auto ap=ki.leftCols<2>().eval();
    out.jb=P*ap/(2*r);
    const Eigen::Matrix3d ju=-((P*d)*out.b.transpose()+out.b.dot(d)*P+out.b*d.transpose()*P)/(r*r);
    out.jdminus=.5*ju*ap-P*ap/(h*r);
    out.jdplus=.5*ju*ap+P*ap/(h*r);
    const Eigen::Matrix3d qb=-skew(out.bdot+w.cross(out.b))+skew(out.b)*skew(w);
    out.jqminus=qb*out.jb+skew(out.b)*out.jdminus;
    out.jqplus=qb*out.jb+skew(out.b)*out.jdplus;
    const Eigen::Vector3d b=out.b.normalized();
    const Eigen::Vector3d bd=(Eigen::Matrix3d::Identity()-b*b.transpose())*out.bdot;
    out.q=b.cross(bd+w.cross(b));
    return out;
}
struct GyroAverageCovariance {
    std::map<double,std::pair<double,double>> samples;
    void add(double timestamp,double duration,double sample_interval) {
        if (duration<=0) return;
        if (!(sample_interval>0) || !std::isfinite(sample_interval))
            throw std::runtime_error("Missing preceding IMU interval for measurement covariance");
        auto& s=samples[timestamp];
        if (s.first>0 && s.second!=sample_interval) throw std::runtime_error("Inconsistent IMU sample interval");
        s.first+=duration;s.second=sample_interval;
    }
    double variance(double h,double density) const {
        double duration=0,sum=0;
        for (const auto& entry:samples) { const auto& s=entry.second; duration+=s.first;sum+=s.first*s.first/s.second; }
        if (!(h>0) || std::abs(duration-h)>1e-6) throw std::runtime_error("Incomplete gyro averaging interval");
        return density*density*sum/(h*h);
    }
};
}
