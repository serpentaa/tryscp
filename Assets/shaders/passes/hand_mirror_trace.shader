// hand_mirror_trace.shader
// Вычислительный шейдер трассировки фотонов от плоского ручного зеркала (строго 1 отскок: Источник -> Зеркало -> Поверхность)

import sbox.compute.v1;

// Все буферы объявлены через базовый float4/uint, чтобы препроцессор Borealis
// не падал при подъёме объявлений буферов над пользовательскими struct:
// BvhNode      = 32 байта = 2 x float4
// BvhTriangle  = 48 байт = 3 x float4
// LightSource  = 48 байт = 3 x float4
// Photon       = 48 байт = 3 x float4
StructuredBuffer<float4>   BvhNodes;
StructuredBuffer<float4>   BvhTriangles;
StructuredBuffer<float4>   LightSources;
RWStructuredBuffer<float4> MirrorPhotons;
RWStructuredBuffer<uint>   PhotonCounter;

int    LightCount;
int    MaxPhotons;
uint   FrameIndex;

float3 MirrorPositionWS;
float3 MirrorNormalWS;
float3 MirrorRightWS;
float3 MirrorUpWS;
float2 MirrorSize;
float  MirrorReflectance;
float  MaxTraceDistance;

static const float BVH_TIE = 0.01;

// Трассировка по SAH-BVH (алгоритм из sbox/classes/bvh.slangh)
bool TraceBvh( float3 vOrigin, float3 vDirection, float flMaxDistance, out float outDistance, bool bAnyHit )
{
    outDistance = flMaxDistance;

    if ( !all( isfinite( vOrigin ) ) || !all( isfinite( vDirection ) ) )
        return false;

    float3 vInverse = 1.0 / vDirection;
    bool bFound = false;
    bool bFacing = false;

    uint nFloat4s, nStride;
    BvhNodes.GetDimensions( nFloat4s, nStride );
    int nNodes = int( nFloat4s / 2u );

    int i = 0;
    while ( i < nNodes )
    {
        float4 node0 = BvhNodes[i * 2 + 0];
        float4 node1 = BvhNodes[i * 2 + 1];

        float3 mins = node0.xyz;
        int    skip = asint( node0.w );
        float3 maxs = node1.xyz;
        int    leaf = asint( node1.w );

        float3 t0 = ( mins - vOrigin ) * vInverse;
        float3 t1 = ( maxs - vOrigin ) * vInverse;
        float3 lo = min( t0, t1 );
        float3 hi = max( t0, t1 );
        float flNear = max( max( lo.x, lo.y ), lo.z );
        float flFar = min( min( hi.x, hi.y ), hi.z );

        if ( flNear > flFar || flFar < 0.0 || flNear > outDistance + BVH_TIE )
        {
            i = skip;
            continue;
        }

        if ( leaf < 0 )
        {
            i++;
            continue;
        }

        int nEnd = ( leaf >> 3 ) + ( leaf & 7 );
        for ( int t = leaf >> 3; t < nEnd; t++ )
        {
            float3 triA  = BvhTriangles[t * 3 + 0].xyz;
            float3 triAB = BvhTriangles[t * 3 + 1].xyz;
            float3 triAC = BvhTriangles[t * 3 + 2].xyz;

            float3 p = cross( vDirection, triAC );
            float flDeterminant = dot( triAB, p );
            if ( abs( flDeterminant ) < 1e-12 )
                continue;

            float3 s = vOrigin - triA;
            float u = dot( s, p ) / flDeterminant;
            float3 q = cross( s, triAB );
            float v = dot( vDirection, q ) / flDeterminant;
            float flDistance = dot( triAC, q ) / flDeterminant;

            bool bFront = flDeterminant > 0.0;
            float flLimit = ( !bFound || bFront == bFacing ) ? outDistance : outDistance + ( bFront ? BVH_TIE : -BVH_TIE );

            if ( u < 0.0 || v < 0.0 || u + v > 1.0 || flDistance <= 0.0 || flDistance >= flLimit )
                continue;

            outDistance = flDistance;
            bFound = true;
            bFacing = bFront;
        }

        if ( bFound && bAnyHit )
            return true;

        i = skip;
    }

    return bFound;
}

uint PcgHash( uint v )
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ( ( state >> ( ( state >> 28u ) + 4u ) ) ^ state ) * 277803737u;
    return ( word >> 22u ) ^ word;
}

float RandFloat( inout uint seed )
{
    seed = PcgHash( seed );
    return float( seed ) * ( 1.0 / 4294967296.0 );
}

float2 SampleHammersley2D( uint index, uint totalCount, uint frame )
{
    uint frameSeed = PcgHash( frame * 9277u + 2654435761u );
    float2 shift = float2( RandFloat( frameSeed ), RandFloat( frameSeed ) );

    uint bits = reversebits( index );
    float u = frac( ( float( index ) + 0.5 ) / float( totalCount ) + shift.x );
    float v = frac( float( bits ) * ( 1.0 / 4294967296.0 ) + shift.y );
    return float2( u, v );
}

float PointLightWindow( float dist, float radius )
{
    if ( radius <= 0.0 ) return 1.0;
    if ( dist >= radius ) return 0.0;
    float ratio = dist / radius;
    float r2 = ratio * ratio;
    float w = saturate( 1.0 - r2 * r2 );
    return w * w;
}

[shader( "compute" )]
[numthreads( 64, 1, 1 )]
void MainCs( uint3 id : SV_DispatchThreadID )
{
    uint photonIdx = id.x;
    if ( photonIdx >= (uint)MaxPhotons || LightCount <= 0 )
        return;

    uint seed = PcgHash( photonIdx * 1973u + FrameIndex * 9277u + 31337u );

    int sourceIndex = min( int( RandFloat( seed ) * float( LightCount ) ), LightCount - 1 );
    float sourcePdf = 1.0 / float( LightCount );

    float4 l0 = LightSources[sourceIndex * 3 + 0];
    float4 l1 = LightSources[sourceIndex * 3 + 1];
    float4 l2 = LightSources[sourceIndex * 3 + 2];

    float3 lightPos    = l0.xyz;
    float  lightRadius = l0.w;
    float3 lightDir    = l1.xyz;
    int    lightType   = asint( l1.w );
    float3 lightColor  = l2.xyz;

    float2 uv = SampleHammersley2D( photonIdx, (uint)MaxPhotons, FrameIndex );
    float2 localXY = ( uv - 0.5 ) * MirrorSize;
    float3 pointOnMirror = MirrorPositionWS + MirrorRightWS * localXY.x + MirrorUpWS * localXY.y;

    float mirrorArea = MirrorSize.x * MirrorSize.y;
    if ( mirrorArea <= 1e-6 )
        return;

    float3 incidentDir;
    float3 rayOrigin;
    float  distToMirror;
    float  distanceAtten = 1.0;

    if ( lightType == 0 )
    {
        float3 toMirror = pointOnMirror - lightPos;
        distToMirror = length( toMirror );
        if ( distToMirror <= 1e-4 )
            return;

        float window = PointLightWindow( distToMirror, lightRadius );
        if ( window <= 0.0 )
            return;

        incidentDir = toMirror / distToMirror;
        rayOrigin = lightPos;
        distanceAtten = window / max( distToMirror * distToMirror, 0.01 );
    }
    else
    {
        float dirLen = length( lightDir );
        if ( dirLen <= 1e-5 )
            return;

        incidentDir = lightDir / dirLen;
        distToMirror = MaxTraceDistance;
        rayOrigin = pointOnMirror - incidentDir * distToMirror;
        distanceAtten = 1.0;
    }

    float cosThetaIn = -dot( incidentDir, MirrorNormalWS );
    if ( cosThetaIn <= 1e-4 )
        return;

    float dummyDist;
    if ( distToMirror > 0.1 && TraceBvh( rayOrigin, incidentDir, distToMirror - 0.05, dummyDist, true ) )
        return;

    float3 reflectedDir = normalize( incidentDir - 2.0 * dot( incidentDir, MirrorNormalWS ) * MirrorNormalWS );

    float3 bounceOrigin = pointOnMirror + MirrorNormalWS * 0.05;
    float hitDist;
    if ( !TraceBvh( bounceOrigin, reflectedDir, MaxTraceDistance, hitDist, false ) )
        return;

    float geomFactor = ( MirrorReflectance * mirrorArea * cosThetaIn * distanceAtten ) / ( float( MaxPhotons ) * sourcePdf );
    float3 photonFlux = lightColor * geomFactor;

    float scalarEnergy = dot( photonFlux, float3( 0.2126, 0.7152, 0.0722 ) );
    if ( scalarEnergy <= 1e-6 )
        return;

    uint writeIdx;
    InterlockedAdd( PhotonCounter[0], 1, writeIdx );
    if ( writeIdx < (uint)MaxPhotons )
    {
        float3 hitPos = bounceOrigin + reflectedDir * hitDist;
        MirrorPhotons[writeIdx * 3 + 0] = float4( hitPos, scalarEnergy );
        MirrorPhotons[writeIdx * 3 + 1] = float4( reflectedDir, 0.0 );
        MirrorPhotons[writeIdx * 3 + 2] = float4( photonFlux, 0.0 );
    }
}
