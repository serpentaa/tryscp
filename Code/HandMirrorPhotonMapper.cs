using Sandbox.Rendering;
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace Sandbox;

/// <summary>
/// Компонент физически обоснованного отражения света ручным зеркалом (1 отскок: Источник -> Зеркало -> Поверхность).
/// Вешается на GameObject зеркала. Отражающая сторона зеркала направлена вдоль локальной оси Up.
/// </summary>
[Title( "Hand Mirror Photon Mapper" )]
[Category( "Rendering" )]
public sealed class HandMirrorPhotonMapper : Component, Component.ExecuteInEditor
{
	public enum QualityLevel
	{
		Low = 256,
		Medium = 1024,
		High = 2048
	}

	[Property, Title( "Качество (фотонов на кадр)" )]
	public QualityLevel Quality { get; set; } = QualityLevel.Medium;

	[Property, Title( "Размер зеркала (ширина × высота)" )]
	public Vector2 MirrorSize { get; set; } = new Vector2( 24.0f, 32.0f );

	[Property, Title( "Коэффициент отражения зеркала" ), Range( 0.0f, 1.0f )]
	public float Reflectance { get; set; } = 0.92f;

	[Property, Title( "Радиус сплатта (мировые единицы)" ), Range( 1.0f, 128.0f )]
	public float SplatRadius { get; set; } = 24.0f;

	[Property, Title( "Макс. дистанция трассировки" ), Range( 64.0f, 16384.0f )]
	public float MaxTraceDistance { get; set; } = 4096.0f;

	[Property, Group( "Debug" ), Title( "Показывать лучи в редакторе" )]
	public bool DrawDebugGizmos { get; set; } = true;

	[Property, Group( "Debug" ), Title( "Количество тестовых лучей" ), Range( 1, 64 )]
	public int DebugRayCount { get; set; } = 16;

	// GPU-ресурсы
	private ComputeShader _traceCs;
	private ComputeShader _splatCs;
	private Material _blitMaterial;

	private GpuBuffer<LightSourceData> _lightBuffer;
	private GpuBuffer<PhotonData> _photonBuffer;
	private GpuBuffer<uint> _photonCounterBuffer;

	// Буферы BVH для sbox/classes/bvh.slangh ("BvhNodes" и "BvhTriangles")
	private GpuBuffer<BvhNodeData> _bvhNodesBuffer;
	private GpuBuffer<BvhTriangleData> _bvhTrianglesBuffer;

	private CommandList _renderCmdList;
	private CameraComponent _attachedCamera;

	private uint _frameIndex;
	private int _allocatedPhotonCapacity;

	// Реестр активных источников света в сцене
	private static readonly List<HandMirrorLight> s_activeLights = new();
	private readonly LightSourceData[] _lightUploadArray = new LightSourceData[64];

	[StructLayout( LayoutKind.Sequential, Size = 48 )]
	public struct LightSourceData
	{
		public Vector3 Position;
		public float Radius;
		public Vector3 Direction;
		public int Type;
		public Vector3 Color;
		public float Padding;
	}

	[StructLayout( LayoutKind.Sequential, Size = 48 )]
	public struct PhotonData
	{
		public Vector3 Position;
		public float Energy;
		public Vector3 Direction;
		public float Padding;
		public Vector3 Flux;
		public float Padding2;
	}

	// Точное соответствие структурам BvhNode и BvhTriangle из sbox/classes/bvh.slangh
	[StructLayout( LayoutKind.Sequential, Size = 32 )]
	private struct BvhNodeData
	{
		public Vector3 Mins;
		public int Skip;
		public Vector3 Maxs;
		public int Leaf;
	}

	[StructLayout( LayoutKind.Sequential, Size = 48 )]
	private struct BvhTriangleData
	{
		public Vector3 A;
		public uint Id;
		public Vector3 AB;
		public uint Unused0;
		public Vector3 AC;
		public uint Unused1;
	}

	internal static void RegisterLightComponent( HandMirrorLight light )
	{
		if ( !s_activeLights.Contains( light ) )
			s_activeLights.Add( light );
	}

	internal static void UnregisterLightComponent( HandMirrorLight light )
	{
		s_activeLights.Remove( light );
	}

	protected override void OnAwake()
	{
		_traceCs = new ComputeShader( "shaders/passes/hand_mirror_trace.shader" );
		_splatCs = new ComputeShader( "shaders/passes/hand_mirror_splat.shader" );
		_blitMaterial = Material.FromShader( "shaders/passes/hand_mirror_blit.shader" );

		_renderCmdList = new CommandList( "Hand Mirror Photon Mapping" );

		_lightBuffer = new GpuBuffer<LightSourceData>( 64, GpuBuffer.UsageFlags.Structured, "Mirror Light Sources" );
		_photonCounterBuffer = new GpuBuffer<uint>( 1, GpuBuffer.UsageFlags.Structured, "Mirror Photon Counter" );

		EnsurePhotonBufferCapacity( (int)Quality );
		AttachToMainCamera();
	}

	private void EnsurePhotonBufferCapacity( int requiredCount )
	{
		if ( _photonBuffer is not null && _allocatedPhotonCapacity >= requiredCount )
			return;

		_photonBuffer?.Dispose();
		_allocatedPhotonCapacity = Math.Max( requiredCount, 256 );
		_photonBuffer = new GpuBuffer<PhotonData>( _allocatedPhotonCapacity, GpuBuffer.UsageFlags.Structured, "Mirror Photons" );
	}

	private void AttachToMainCamera()
	{
		var cam = Scene?.Camera;
		if ( cam == _attachedCamera )
			return;

		if ( _attachedCamera is not null && _attachedCamera.IsValid() )
		{
			_attachedCamera.RemoveCommandList( _renderCmdList );
		}

		_attachedCamera = cam;
		if ( _attachedCamera is not null && _attachedCamera.IsValid() )
		{
			_attachedCamera.AddCommandList( _renderCmdList, Stage.AfterOpaque, 50 );
		}
	}

	/// <summary>
	/// Построение SAH-BVH из треугольников геометрии уровня (по 3 вершины на треугольник)
	/// в формате sbox/classes/bvh.slangh.
	/// </summary>
	public void BuildLevelBvh( ReadOnlySpan<Vector3> triangleVertices )
	{
		_bvhNodesBuffer?.Dispose();
		_bvhTrianglesBuffer?.Dispose();
		_bvhNodesBuffer = null;
		_bvhTrianglesBuffer = null;

		int triCount = triangleVertices.Length / 3;
		if ( triCount <= 0 )
			return;

		var source = new BvhTriangleData[triCount];
		var boxes = new (Vector3 Mins, Vector3 Maxs)[triCount];
		var centroids = new Vector3[triCount];

		for ( int i = 0; i < triCount; i++ )
		{
			Vector3 a = triangleVertices[i * 3];
			Vector3 b = triangleVertices[i * 3 + 1];
			Vector3 c = triangleVertices[i * 3 + 2];

			source[i] = new BvhTriangleData
			{
				A = a,
				Id = (uint)i,
				AB = b - a,
				AC = c - a
			};

			var lo = Vector3.Min( a, Vector3.Min( b, c ) );
			var hi = Vector3.Max( a, Vector3.Max( b, c ) );
			boxes[i] = (lo, hi);
			centroids[i] = (lo + hi) * 0.5f;
		}

		var order = new int[triCount];
		for ( int i = 0; i < triCount; i++ ) order[i] = i;

		var nodes = BuildBvhNodes( boxes, centroids, order, 0, triCount );
		for ( int i = 0; i < nodes.Count; i++ )
		{
			var n = nodes[i];
			n.Skip += i;
			nodes[i] = n;
		}

		var orderedTriangles = new BvhTriangleData[triCount];
		for ( int i = 0; i < triCount; i++ )
			orderedTriangles[i] = source[order[i]];

		_bvhNodesBuffer = new GpuBuffer<BvhNodeData>( nodes.Count, GpuBuffer.UsageFlags.Structured, "BvhNodes" );
		_bvhNodesBuffer.SetData( CollectionsMarshal.AsSpan( nodes ) );

		_bvhTrianglesBuffer = new GpuBuffer<BvhTriangleData>( orderedTriangles.Length, GpuBuffer.UsageFlags.Structured, "BvhTriangles" );
		_bvhTrianglesBuffer.SetData( orderedTriangles.AsSpan() );
	}

	private static List<BvhNodeData> BuildBvhNodes( (Vector3 Mins, Vector3 Maxs)[] boxes, Vector3[] centroids, int[] order, int first, int count )
	{
		var mins = new Vector3( float.MaxValue );
		var maxs = new Vector3( float.MinValue );
		var cMins = mins;
		var cMaxs = maxs;

		for ( int i = first; i < first + count; i++ )
		{
			var (lo, hi) = boxes[order[i]];
			mins = Vector3.Min( mins, lo );
			maxs = Vector3.Max( maxs, hi );
			cMins = Vector3.Min( cMins, centroids[order[i]] );
			cMaxs = Vector3.Max( cMaxs, centroids[order[i]] );
		}

		if ( count <= 4 )
		{
			return new List<BvhNodeData> { new BvhNodeData { Mins = mins, Maxs = maxs, Leaf = (first << 3) | count, Skip = 1 } };
		}

		var extent = cMaxs - cMins;
		int axis = 0;
		if ( extent.y > extent.x ) axis = 1;
		if ( extent.z > extent[axis] ) axis = 2;

		int half = count / 2;
		if ( extent[axis] > 1e-5f )
		{
			float mid = (cMins[axis] + cMaxs[axis]) * 0.5f;
			int split = 0;
			for ( int i = first; i < first + count; i++ )
			{
				if ( centroids[order[i]][axis] < mid )
				{
					(order[i], order[first + split]) = (order[first + split], order[i]);
					split++;
				}
			}
			if ( split > 0 && split < count )
				half = split;
		}

		var left = BuildBvhNodes( boxes, centroids, order, first, half );
		var right = BuildBvhNodes( boxes, centroids, order, first + half, count - half );

		var result = new List<BvhNodeData>( 1 + left.Count + right.Count )
		{
			new BvhNodeData { Mins = mins, Maxs = maxs, Leaf = -1, Skip = 1 + left.Count + right.Count }
		};
		result.AddRange( left );
		result.AddRange( right );
		return result;
	}

	protected override void OnPreRender()
	{
		AttachToMainCamera();

		if ( _renderCmdList is null )
			return;

		_renderCmdList.Reset();

		if ( !Active || _attachedCamera is null || _bvhNodesBuffer is null || _bvhTrianglesBuffer is null || _blitMaterial is null )
		{
			_renderCmdList.Enabled = false;
			return;
		}

		int lightCount = 0;
		for ( int i = 0; i < s_activeLights.Count && lightCount < _lightUploadArray.Length; i++ )
		{
			var src = s_activeLights[i];
			if ( !src.IsValid() || !src.Active )
				continue;

			_lightUploadArray[lightCount++] = new LightSourceData
			{
				Position = src.WorldPosition,
				Radius = src.Radius,
				Direction = src.WorldRotation.Forward,
				Type = (int)src.LightType,
				Color = new Vector3( src.Color.r, src.Color.g, src.Color.b ) * src.Intensity,
				Padding = 0.0f
			};
		}

		if ( lightCount == 0 )
		{
			_renderCmdList.Enabled = false;
			return;
		}

		_renderCmdList.Enabled = true;

		int maxPhotons = (int)Quality;
		EnsurePhotonBufferCapacity( maxPhotons );
		_frameIndex++;

		_lightBuffer.SetData( _lightUploadArray.AsSpan( 0, lightCount ) );

		var attrs = _renderCmdList.Attributes;

		// --- Этап 1: Трассировка фотонов от зеркала (1 отскок) ---
		_renderCmdList.Clear( _photonCounterBuffer, 0 );

		attrs.Set( "BvhNodes", _bvhNodesBuffer );
		attrs.Set( "BvhTriangles", _bvhTrianglesBuffer );
		attrs.Set( "LightSources", _lightBuffer );
		attrs.Set( "MirrorPhotons", _photonBuffer );
		attrs.Set( "PhotonCounter", _photonCounterBuffer );

		attrs.Set( "LightCount", lightCount );
attrs.Set( "MaxPhotons", maxPhotons );
		attrs.Set( "FrameIndex", (int)_frameIndex );
		var rot = WorldRotation;
		attrs.Set( "MirrorPositionWS", WorldPosition );
		attrs.Set( "MirrorNormalWS", rot.Up );
		attrs.Set( "MirrorRightWS", rot.Right );
		attrs.Set( "MirrorUpWS", rot.Forward );
		attrs.Set( "MirrorSize", MirrorSize );
		attrs.Set( "MirrorReflectance", Reflectance );
		attrs.Set( "MaxTraceDistance", MaxTraceDistance );
		_renderCmdList.DispatchCompute( _traceCs, maxPhotons, 1, 1 );
		_renderCmdList.UavBarrier( _photonBuffer );
		_renderCmdList.UavBarrier( _photonCounterBuffer );
		// --- Этап 2: Тайловый экранный сплаттинг ---
		var splatRt = _renderCmdList.GetRenderTarget( "HandMirrorSplat", ImageFormat.RGBA16161616F, sizeFactor: 1 );
		_renderCmdList.Clear( splatRt, Color.Transparent );
		attrs.Set( "PhotonSplat", splatRt.ColorTexture );
		attrs.Set( "SplatRadius", SplatRadius );
		_renderCmdList.DispatchCompute( _splatCs, _renderCmdList.ViewportSize );
		_renderCmdList.UavBarrier( splatRt );
		// --- Этап 3: Аддитивное наложение на сцену ---
		_renderCmdList.Blit( _blitMaterial );
		_renderCmdList.ReleaseRenderTarget( splatRt );
	}
	protected override void DrawGizmos()
	{
		if ( !DrawDebugGizmos )
			return;
		var pos = WorldPosition;
		var rot = WorldRotation;
		var normal = rot.Up;
		var right = rot.Right;
		var forward = rot.Forward;
		var halfSize = MirrorSize * 0.5f;
		Gizmo.Transform = global::Transform.Zero;
		Gizmo.Draw.Color = Color.Cyan;
		var c0 = pos - right * halfSize.x - forward * halfSize.y;
		var c1 = pos + right * halfSize.x - forward * halfSize.y;
		var c2 = pos + right * halfSize.x + forward * halfSize.y;
		var c3 = pos - right * halfSize.x + forward * halfSize.y;
		Gizmo.Draw.Line( c0, c1 );
		Gizmo.Draw.Line( c1, c2 );
		Gizmo.Draw.Line( c2, c3 );
		Gizmo.Draw.Line( c3, c0 );
		Gizmo.Draw.Color = Color.Blue;
		Gizmo.Draw.Line( pos, pos + normal * 16.0f );
		foreach ( var light in s_activeLights )
		{
			if ( !light.IsValid() || !light.Active )
				continue;
			int grid = Math.Max( 1, (int)MathF.Sqrt( DebugRayCount ) );
			for ( int gx = 0; gx < grid; gx++ )
			{
				for ( int gy = 0; gy < grid; gy++ )
				{
					float u = (gx + 0.5f) / grid - 0.5f;
					float v = (gy + 0.5f) / grid - 0.5f;
					var pointOnMirror = pos + right * (u * MirrorSize.x) + forward * (v * MirrorSize.y);
					Vector3 incidentDir;
					Vector3 rayOrigin;
					float distToMirror;
					if ( light.LightType == HandMirrorLight.SourceType.Point )
					{
						var toMirror = pointOnMirror - light.WorldPosition;
						distToMirror = toMirror.Length;
						if ( distToMirror <= 1e-4f || (light.Radius > 0 && distToMirror > light.Radius) )
							continue;
						incidentDir = toMirror / distToMirror;
						rayOrigin = light.WorldPosition;
					}
					else
					{
						incidentDir = light.WorldRotation.Forward.Normal;
						distToMirror = MaxTraceDistance;
						rayOrigin = pointOnMirror - incidentDir * distToMirror;
					}
					if ( -Vector3.Dot( incidentDir, normal ) <= 1e-4f )
						continue;
					var inTrace = Scene.Trace.Ray( rayOrigin, pointOnMirror - normal * 0.5f )
					.IgnoreGameObjectHierarchy( GameObject )
					.Run();
					if ( inTrace.Hit )
					{
						Gizmo.Draw.Color = Color.Gray.WithAlpha( 0.4f );
						Gizmo.Draw.Line( rayOrigin, inTrace.HitPosition );
						continue;
					}
					Gizmo.Draw.Color = Color.Yellow.WithAlpha( 0.6f );
					Gizmo.Draw.Line( light.LightType == HandMirrorLight.SourceType.Point ? rayOrigin : pointOnMirror - incidentDir * 64.0f, pointOnMirror );
					var reflectedDir = (incidentDir - 2.0f * Vector3.Dot( incidentDir, normal ) * normal).Normal;
					var bounceStart = pointOnMirror + normal * 0.5f;
					var outTrace = Scene.Trace.Ray( bounceStart, bounceStart + reflectedDir * MaxTraceDistance )
					.IgnoreGameObjectHierarchy( GameObject )
					.Run();
					Gizmo.Draw.Color = new Color( 1.0f, 0.45f, 0.0f, 0.85f );
					if ( outTrace.Hit )
					{
						Gizmo.Draw.Line( pointOnMirror, outTrace.HitPosition );
						Gizmo.Draw.SolidSphere( outTrace.HitPosition, 1.5f );
					}
					else
					{
						Gizmo.Draw.Line( pointOnMirror, bounceStart + reflectedDir * 128.0f );
					}
				}
			}
		}
	}
	protected override void OnDestroy()
	{
		if ( _attachedCamera is not null && _attachedCamera.IsValid() )
		{
			_attachedCamera.RemoveCommandList( _renderCmdList );
		}
		_photonBuffer?.Dispose();
		_photonCounterBuffer?.Dispose();
		_lightBuffer?.Dispose();
		_bvhNodesBuffer?.Dispose();
		_bvhTrianglesBuffer?.Dispose();
		base.OnDestroy();
	}
}
/// 
/// Компонент источника света, чей свет может отражаться ручным зеркалом.
/// 
[Title( "Hand Mirror Light Source" )]
[Category( "Rendering" )]
public sealed class HandMirrorLight : Component
{
	public enum SourceType
	{
		Point = 0,
		Directional = 1
	}
	[Property, Title( "Тип источника" )]
	public SourceType LightType { get; set; } = SourceType.Point;
	[Property, Title( "Цвет света" )]
	public Color Color { get; set; } = Color.White;
	[Property, Title( "Интенсивность" ), Range( 0.0f, 10000.0f )]
	public float Intensity { get; set; } = 500.0f;
	[Property, Title( "Радиус действия (для точечного)" ), Range( 1.0f, 8192.0f )]
	public float Radius { get; set; } = 512.0f;
	protected override void OnEnabled()
	{
		HandMirrorPhotonMapper.RegisterLightComponent( this );
	}
	protected override void OnDisabled()
	{
		HandMirrorPhotonMapper.UnregisterLightComponent( this );
	}
}
