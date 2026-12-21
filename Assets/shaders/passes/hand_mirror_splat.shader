// hand_mirror_splat.shader
// Тайловый image-space photon splatting (16x16 тайлы с groupshared отбором фотонов)

import sbox.compute.v1;

Texture2D<float4>        DepthChainDownsample;
StructuredBuffer<float4> MirrorPhotons;
StructuredBuffer<uint>   PhotonCounter;
RWTexture2D<float4>      PhotonSplat;

float SplatRadius;
int   MaxPhotons;

static const uint TILE_SIZE = 16;
static const uint MAX_TILE_PHOTONS = 256;

groupshared uint gs_TileMinDepthUint;
groupshared uint gs_TileMaxDepthUint;
groupshared uint gs_TilePhotonCount;
groupshared uint gs_TilePhotons[256];

float GetNormalizedDepth( float2 screenPosition )
{
    float depth = DepthChainDownsample.Load( int3( screenPosition, 0 ) ).r;
    float overlayStart = 1.0 - 0.01;
    if ( depth > overlayStart )
    {
        float t = saturate( ( depth - overlayStart ) / 0.01 );
        depth = lerp( g_flViewportMinZ, g_flViewportMaxZ, t );
    }
    return saturate( ( depth - g_flViewportMinZ ) / max( g_flViewportMaxZ - g_flViewportMinZ, 1e-6 ) );
}

float3 GetWorldPositionFromDepth( float2 screenPosition, float normDepth )
{
    float3 vRay = float3( screenPosition * g_vInvViewportSize, normDepth );
    vRay.y = 1.0 - vRay.y;
    vRay.xy = 2.0 * vRay.xy - 1.0;

    float4 vWorldPos = mul( g_matProjectionToWorld, float4( vRay, 1.0 ) );
    vWorldPos.xyz /= max( vWorldPos.w, 1e-10 );
    return vWorldPos.xyz + g_vCameraPositionWs;
}

float NormalizedQuarticKernel( float dist, float radius )
{
    if ( dist >= radius ) return 0.0;
    float q = 1.0 - ( dist * dist ) / ( radius * radius );
    return ( 3.0 / ( 3.14159265 * radius * radius ) ) * q * q;
}

float3 ReconstructNormalFromDepth( float2 pixelPos, float3 centerWorldPos )
{
    float2 pR = pixelPos + float2( 1.0, 0.0 );
    float2 pL = pixelPos - float2( 1.0, 0.0 );
    float2 pD = pixelPos + float2( 0.0, 1.0 );
    float2 pU = pixelPos - float2( 0.0, 1.0 );

    float3 posR = GetWorldPositionFromDepth( pR, GetNormalizedDepth( pR ) );
    float3 posL = GetWorldPositionFromDepth( pL, GetNormalizedDepth( pL ) );
    float3 posD = GetWorldPositionFromDepth( pD, GetNormalizedDepth( pD ) );
    float3 posU = GetWorldPositionFromDepth( pU, GetNormalizedDepth( pU ) );

    float3 dX1 = posR - centerWorldPos;
    float3 dX2 = centerWorldPos - posL;
    float3 dX = ( dot( dX1, dX1 ) < dot( dX2, dX2 ) ) ? dX1 : dX2;

    float3 dY1 = posD - centerWorldPos;
    float3 dY2 = centerWorldPos - posU;
    float3 dY = ( dot( dY1, dY1 ) < dot( dY2, dY2 ) ) ? dY1 : dY2;

    float3 n = cross( dY, dX );
    float lenSq = dot( n, n );
    if ( lenSq <= 1e-12 )
        return float3( 0.0, 0.0, 0.0 );

    return n * rsqrt( lenSq );
}

[shader( "compute" )]
[numthreads( 16, 16, 1 )]
void MainCs( uint3 dispatchId : SV_DispatchThreadID, uint3 groupId : SV_GroupID, uint groupIndex : SV_GroupIndex )
{
    uint width, height;
    PhotonSplat.GetDimensions( width, height );

    if ( groupIndex == 0 )
    {
        gs_TileMinDepthUint = 0xFFFFFFFFu;
        gs_TileMaxDepthUint = 0u;
        gs_TilePhotonCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    bool inBounds = ( dispatchId.x < width ) && ( dispatchId.y < height );
    float2 pixelPos = float2( dispatchId.xy ) + 0.5;
    float normDepth = 1.0;
    float3 worldPos = float3( 0.0, 0.0, 0.0 );
    bool validPixel = false;

    if ( inBounds )
    {
        normDepth = GetNormalizedDepth( pixelPos );
        if ( normDepth > 0.0001 && normDepth < 0.9999 )
        {
            validPixel = true;
            worldPos = GetWorldPositionFromDepth( pixelPos, normDepth );
            uint depthUint = asuint( normDepth );
            InterlockedMin( gs_TileMinDepthUint, depthUint );
            InterlockedMax( gs_TileMaxDepthUint, depthUint );
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if ( gs_TileMinDepthUint > gs_TileMaxDepthUint )
    {
        if ( inBounds ) PhotonSplat[dispatchId.xy] = float4( 0.0, 0.0, 0.0, 0.0 );
        return;
    }

    uint totalPhotons = min( PhotonCounter[0], (uint)MaxPhotons );
    float2 tileMinPx = float2( groupId.xy * TILE_SIZE );
    float2 tileMaxPx = tileMinPx + float2( TILE_SIZE, TILE_SIZE );
    float2 viewportSize = float2( width, height );

    for ( uint baseIdx = 0; baseIdx < totalPhotons; baseIdx += 256u )
    {
        uint pIdx = baseIdx + groupIndex;
        if ( pIdx < totalPhotons )
        {
            float3 photonPos = MirrorPhotons[pIdx * 3 + 0].xyz;
            float3 relPos = photonPos - g_vCameraPositionWs;
            float4 clipPos = mul( g_matWorldToProjection, float4( relPos, 1.0 ) );

            if ( clipPos.w > -SplatRadius )
            {
                float invW = 1.0 / max( clipPos.w, 0.05 );
                float2 ndc = clipPos.xy * invW;
                float2 screenUv = float2( ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5 );
                float2 centerPx = screenUv * viewportSize;

                float projScale = max( abs( g_matWorldToProjection[0][0] ), abs( g_matWorldToProjection[1][1] ) );
                float radiusPx = SplatRadius * projScale * 0.5 * max( viewportSize.x, viewportSize.y ) * invW + 2.0;

                if ( centerPx.x + radiusPx >= tileMinPx.x && centerPx.x - radiusPx <= tileMaxPx.x &&
                     centerPx.y + radiusPx >= tileMinPx.y && centerPx.y - radiusPx <= tileMaxPx.y )
                {
                    uint slot;
                    InterlockedAdd( gs_TilePhotonCount, 1, slot );
                    if ( slot < MAX_TILE_PHOTONS )
                    {
                        gs_TilePhotons[slot] = pIdx;
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if ( !inBounds )
        return;

    if ( !validPixel || gs_TilePhotonCount == 0 )
    {
        PhotonSplat[dispatchId.xy] = float4( 0.0, 0.0, 0.0, 0.0 );
        return;
    }

    float3 normal = ReconstructNormalFromDepth( pixelPos, worldPos );
    if ( dot( normal, normal ) <= 1e-6 )
    {
        PhotonSplat[dispatchId.xy] = float4( 0.0, 0.0, 0.0, 0.0 );
        return;
    }

    uint countInTile = min( gs_TilePhotonCount, MAX_TILE_PHOTONS );
    float3 irradiance = float3( 0.0, 0.0, 0.0 );

    for ( uint i = 0; i < countInTile; i++ )
    {
        uint idx = gs_TilePhotons[i];
        float3 photonPos  = MirrorPhotons[idx * 3 + 0].xyz;
        float3 photonDir  = MirrorPhotons[idx * 3 + 1].xyz;
        float3 photonFlux = MirrorPhotons[idx * 3 + 2].xyz;

        float3 delta = worldPos - photonPos;
        float distSq = dot( delta, delta );
        if ( distSq >= SplatRadius * SplatRadius )
            continue;

        float cosOut = dot( normal, -photonDir );
        if ( cosOut <= 0.0 )
            continue;

        float dist = sqrt( distSq );
        float kernel = NormalizedQuarticKernel( dist, SplatRadius );

        irradiance += photonFlux * ( kernel * cosOut );
    }

    PhotonSplat[dispatchId.xy] = float4( irradiance, 0.0 );
}
